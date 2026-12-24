#include "glimmer/target/target_engine.hpp"
#include "glimmer/draft/proposal.hpp"
#include "glimmer/tp/norm_exchange.hpp"
#include "glimmer/tp/tp.hpp"
#include "glimmer/kernels/linear.cuh"
#include "glimmer/prefill/linear.hpp"
#include "glimmer/prefill/transport.hpp"
#include "glimmer/weights/weights.hpp"
#include "control.hpp"
#include "request.hpp"
#include "conversations.hpp"
#include <iostream>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <sstream>
#include <fstream>
#include <memory>
#include <map>
#include <vector>
#include <string>
#include <cmath>
#include <climits>
#include <omp.h>
#include <exception>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <cstdlib>
#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using namespace glimmer;
namespace d=glimmer::draft;
namespace t=glimmer::target;
namespace l=glimmer::linear;
namespace c=glimmer::comm;
using std::string;
using std::vector;
using std::cerr;
using std::cout;
using d::B;
constexpr int H=6656,I=19968,V=202048;
static_assert(sizeof(l::Hit)==sizeof(d::Candidate));
void ck(cudaError_t rc,int line){
    if(rc)throw std::runtime_error("CUDA line "+std::to_string(line)+" "+cudaGetErrorString(rc));
}
#define CU(x) ck((x),__LINE__)
void require(bool ok,string why){if(!ok)throw std::runtime_error(why);}
double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int env(const char* key,int fallback){return getenv(key)?std::stoi(getenv(key)):fallback;}

__global__ void lookup(l::Weight w,const int *ids,B *out,const t::State *from,bool raw=false){
    int r=blockIdx.x,token=ids[(from?from->pos:0)+r];
    if(unsigned(token)>=V)return;
    float sum=0;
    B v[13];
    #pragma unroll
    for(int j=0;j<13;++j){
        int col=j*512+threadIdx.x;
        auto h=w.meta[w.l.param(token,col)];
        int q=(w.codes[w.l.code(token,col)]>>((col&1)*4))&15;
        v[j]=B((q+__half2float(__ushort_as_half(h.offset)))*__half2float(__ushort_as_half(h.scale)));
        sum+=float(v[j])*float(v[j]);
    }
    if(raw){
        for(int j=0;j<13;j++)out[r*H+512*j+threadIdx.x]=v[j];
        return;
    }
    __shared__ float tmp[16];
    for(int k=16;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    if(!(threadIdx.x%32))tmp[threadIdx.x/32]=sum;
    __syncthreads();
    sum=tmp[threadIdx.x%16];
    for(int k=8;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    float inv=1.f/sqrtf(sum/H+1e-5f);
    #pragma unroll
    for(int j=0;j<13;++j)out[r*H+512*j+threadIdx.x]=B(float(v[j])*inv);
}
// lookup skips negative IDs. Do not apply the text embedding norm again.
// image holds only the current chunk, indexed by its row in that chunk.
__global__ void scatter_image(const int* ids,const t::State* state,const B* image,B* out){
    int row=blockIdx.x, token=ids[state->pos+row];
    if(token>=0)return;
    for(int i=threadIdx.x;i<H;i+=blockDim.x)out[row*H+i]=image[row*H+i];
}
__global__ void unpack(B *src,B *a,B *b,B *v,B *gate,int n,int k){
    int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    B z=src[r*(2*n+2*k)+i];
    if(i<n)a[r*n+i]=z;
    else if(i<n+k)b[r*k+i-n]=z;
    else if(i<n+2*k)v[r*k+i-n-k]=z;
    else gate[r*n+i-n-2*k]=z;
}
__global__ void branch(const float *x,B *y){int i=blockIdx.x*256+threadIdx.x;y[i]=B(x[i]);}
__global__ void qdq(t::Quant z,B *x,int k){
    int i=blockIdx.y*k+blockIdx.x*128+threadIdx.x;
    x[i]=B(float(z.a[i])*float(z.scale[blockIdx.y]));
}
__global__ void get_ids(const d::Candidate *h,int *ids){ids[threadIdx.x]=h[threadIdx.x].id;}
__global__ void teacher_ids(const d::State *state,const int *sequence,int *target){
    target[threadIdx.x]=sequence[state->pos+1+threadIdx.x];
}
// Only used for short, non-wrapping prompts. Future rows cannot affect
// causal attention. Remove their draft KV slots and restore the real end.
__global__ void trim_prefix(d::State* s,d::Cache* cache,const t::State* target,int pad,bool draft){
    int i=blockIdx.x,layer=blockIdx.y;
    if(!i&&!layer&&!threadIdx.x)s->pos-=pad;
    if(!draft)return;
    for(int j=threadIdx.x;j<d::K;j+=blockDim.x){
        int idx=(target->pos+i)*d::K+j;
        cache[layer].key[idx]=B(0.f);cache[layer].value[idx]=B(0.f);
    }
}
__global__ void advance_prompt(d::State *state,int rows,const int *target){
    state->committed_count=rows;
    state->pos+=rows;
    if(target)state->anchor=target[min(16,rows)-1];
}
__global__ void advance_serial(d::State *s,const int *target,d::RoundOutput *out){
    int v=target[0];s->anchor=v;s->pos++;
    s->stopped=(--s->remaining<=0||v==200008||v==200001);
    s->committed_count=1;
    out->count=1;out->emitted_ids[0]=v;out->pos=s->pos;out->stop_flag=s->stopped;
}
// Sampled speculation. The host samples each verified row with the serial
// sampler and writes {count, ids...}; commit exactly those rows.
__global__ void advance_sampled(d::State *s,const int *pick,d::RoundOutput *out){
    d::RoundOutput r{};
    for(int i=0;i<pick[0];i++){
        int v=pick[1+i];
        r.emitted_ids[r.count++]=v;
        s->anchor=v;
        if(--s->remaining<=0||v==200001||v==200008)s->stopped=1;
    }
    s->committed_count=r.count;
    s->commit_k=r.count-1;
    s->pos+=r.count;
    r.pos=s->pos;
    r.stop_flag=s->stopped;
    *out=r;
}
__device__ d::Candidate win(d::Candidate x,d::Candidate y){
    return (x.score>y.score||(x.score==y.score&&x.id<y.id))?x:y;
}
__global__ void softcap(float* x,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)x[i]=20.f*tanhf((float(B(x[i]))*0.19611613513818404f)/20.f);
}
__global__ void greedy(const float *x,d::Candidate *hits,int n,int offset){
    int t=threadIdx.x;
    d::Candidate a{-INFINITY,INT_MAX};
    __shared__ d::Candidate tmp[32];
    for(int i=t;i<n;i+=1024){
        float v=float(B(x[blockIdx.x*n+i]))*0.19611613513818404f;
        a=win(a,{20.f*tanhf(v/20.f),offset+i});
    }
    for(int j=16;j;j/=2)a=win(a,{__shfl_xor_sync(~0u,a.score,j),__shfl_xor_sync(~0u,a.id,j)});
    if(t%32==0)tmp[t/32]=a;
    __syncthreads();
    if(t<32){
        a=tmp[t];
        for(int j=16;j;j/=2)a=win(a,{__shfl_xor_sync(~0u,a.score,j),__shfl_xor_sync(~0u,a.id,j)});
        if(!t)hits[blockIdx.x]=a;
    }
}
// Diagnostic single-device simulation of the posted butterfly wire.
// Match both the local and remote casts in tp_collectives.cu at each stage.
__global__ void fold_shards(const float *xs,B *out,int count,int ranks,bool narrow){
    int i=blockIdx.x*256+threadIdx.x;
    auto cast=[=](float x){return narrow?float(B(x)):x;};
    float a=cast(xs[i])+cast(xs[count+i]);
    if(ranks==4){
        float b=cast(xs[2*count+i])+cast(xs[3*count+i]);
        a=cast(a)+cast(b);
    }
    out[i]=B(a);
}
Control control;
struct Arena {
    // The driver rounds every allocation up to 2 MiB, which hundreds of small
    // arrays turn into hundreds of MiB. Pack them while `block` is set, and
    // fill what is left of the blocks later.
    struct Block { char *base; size_t used,size; };
    vector<void*> ptr;
    vector<Block> blocks;
    size_t block=0,bytes=0;
    void *take(size_t n){
        n=(n+511)/512*512;
        for(auto& b:blocks)if(b.size-b.used>=n){
            void *q=b.base+b.used;b.used+=n;
            return q;
        }
        void *q=nullptr;CU(cudaMalloc(&q,std::max(n,block)));ptr.push_back(q);
        if(block>n)blocks.push_back({static_cast<char*>(q),n,block});
        return q;
    }
    template<class T> T *alloc(size_t n,const T *src=nullptr){
        T *q=static_cast<T*>(take(n*sizeof(T)));
        if(src)CU(cudaMemcpy(q,src,n*sizeof(T),cudaMemcpyHostToDevice));
        bytes+=n*sizeof(T);return q;
    }
    B *tensor(const Weights& w,string key){
        const auto& h=w.at(key);
        return alloc<B>(h.bytes/2,(const B*)h.data);
    }
    l::Weight weight(Matrix w,Slice slice){
        auto p=pack(w,slice);
        return {p.layout,alloc<uint8_t>(p.layout.bytes(),p.codes.get()),alloc<Params>(p.layout.entries(),p.params.get())};
    }
    l::Weight weight(Matrix w){return weight(w,{0,w.n,0,w.k});}
    ~Arena(){for(auto p:ptr)cudaFree(p);}
};
struct Mesh {
    int nr,na;
    bool paired=false;
    c::Group all,pairs[2];
    prefill::Group large;
    Mesh(int n,bool hybrid):nr(n),na(hybrid?2:n){
        if(n==1)return;
        vector<int> ids;for(int i=0;i<n;++i)ids.push_back(i);
        bool peer=c::probe(ids);
        require(all.init(ids,peer),"TP init");
        if(all.direct()&&env("GLIMMER_PP_RSAG",1)&&env("GLIMMER_PREFILL",512)>128)
            large.init(n);
        paired=n==4&&(hybrid||env("GLIMMER_DRAFT_TP",1)==2);
        if(paired)for(int i=0;i<2;++i)require(pairs[i].init({2*i,2*i+1},peer),"TP pair init");
        cerr<<"tp="<<nr<<" attn="<<na<<" peer="<<all.direct()<<"\n";
    }
    void verify(){
        if(nr>1)require(all.healthy()&&large.healthy(),"TP fault");
        if(paired)require(pairs[0].healthy()&&pairs[1].healthy(),"TP pair fault");
    }
};
struct Layer {l::Weight q,k,v,gate,o,g,u,down;};
struct Rank: t::Linear {
    int id,n,na,split=1,subgroup=8,tile=64,blocks=8;
    int head_rows=0;
    // Absolute prompt rows, layer-major inside each host page. The two
    // local rings wrap independently and decode can overwrite both
    // completely. The global rows let another conversation use the card.
    // Conversations with a common prefix share its pages.
    using Page=Conversations::Page;
    static constexpr int draft_bytes=d::K*sizeof(B);
    int row_bytes()const{return cfg.heads==32?512:256;}
    int global_bytes()const{return cfg.heads==32?160:80;}
    size_t page_bytes()const{return size_t(d::W)*(78*row_bytes()+10*draft_bytes+26*global_bytes());}
    // Pages this rank must allocate to save rows [from,to).
    int new_pages(int from,int to)const{
        int count=(to+d::W-1)/d::W-int(on->history.size());
        if(from%d::W&&on->history[from/d::W].use_count()>1)count++;
        return std::max(count,0);
    }
    // f(device array, slots in its ring or 0, bytes per row), in page order.
    template<class F> void arrays(bool ring,bool global,F f){
        for(int i=0;i<52;i++)if(i%4!=3){
            f(ring?on->w.keys[i]:nullptr,t::ring,row_bytes());
            f(ring?on->w.values[i]:nullptr,t::ring,row_bytes());
        }
        for(int i=0;i<5;i++){
            f(ring?on->cache[i].key:nullptr,d::W,draft_bytes);
            f(ring?on->cache[i].value:nullptr,d::W,draft_bytes);
        }
        for(int i=3;i<52;i+=4){
            f(global?on->w.keys[i]:nullptr,0,global_bytes());
            f(global?on->w.values[i]:nullptr,0,global_bytes());
        }
    }
    void transfer(int from,int to,bool restore,bool ring=true,bool global=true){
        while(from<to){
            int page=from/d::W,off=from%d::W;
            int count=std::min({to-from,d::W-off,ring?t::ring-from%t::ring:d::W});
            if(int(on->history.size())<=page){
                require(!restore&&page==int(on->history.size()),"missing prompt page");
                on->history.emplace_back(new char[page_bytes()]);
            }else if(!restore&&on->history[page].use_count()>1){
                // Another conversation continues differently from here.
                Page copy(new char[page_bytes()]);
                size_t base=0;
                arrays(false,false,[&](void*,int,int bytes){
                    std::memcpy(copy.get()+base,on->history[page].get()+base,size_t(off)*bytes);
                    base+=size_t(d::W)*bytes;
                });
                on->history[page]=std::move(copy);
            }
            char* base=on->history[page].get();
            arrays(ring,global,[&](void* device,int slots,int bytes){
                if(device){
                    auto gpu=static_cast<char*>(device)+size_t(slots?from%slots:from)*bytes;
                    auto cpu=base+size_t(off)*bytes;
                    if(restore)CU(cudaMemcpy(gpu,cpu,size_t(count)*bytes,cudaMemcpyHostToDevice));
                    else CU(cudaMemcpy(cpu,gpu,size_t(count)*bytes,cudaMemcpyDeviceToHost));
                }
                base+=size_t(d::W)*bytes;
            });
            from+=count;
        }
    }
    bool skip_head=false,rsag=false,tune=false,canonical=true;
    int batch=16,dp=1,allocation=0;
    bool fast_draft=env("GLIMMER_FAST_DRAFT",1);
    int proposal=0;
    bool fuse_sum=false;
    std::string pp_rows=getenv("GLIMMER_PP_ROWS")?getenv("GLIMMER_PP_ROWS"):"exact";
    std::unique_ptr<prefill::Linear> row_lt;
    c::Rank full{},attn{},draft_group{};
    prefill::Link link{};
    c::Wire wire=c::Wire::FP32;
    enum Mode {int8,mixed,bf16,qad} mode=int8;
    Arena mem;
    Layer layers[52];
    int sim=env("GLIMMER_SIM_TP",0),sim_attn=env("GLIMMER_SIM_ATTN",sim);
    std::unique_ptr<prefill::Linear> wide;
    const char* save=getenv("GLIMMER_PP_SAVE");
    bool teacher=getenv("GLIMMER_TEACHER")!=nullptr;
    bool directed=env("GLIMMER_REPLAY_ACCEPTANCE",0);
    l::Weight simulated[52][2][4]{};
    float *partial_rows=nullptr;
    l::Weight head,embedding;
    std::map<string,l::Weight> draft_weights;
    cudaStream_t stream{};
    t::Config cfg{};
    // One conversation on the card. `w` repeats the rank's shared workspace
    // with its own state, KV and taps. Nothing else of a conversation stays
    // on the card between two steps.
    struct Lane {
        t::Workspace w{};
        d::Scratch *buf=nullptr;
        d::State *state=nullptr;
        d::Cache *cache=nullptr;
        d::RoundOutput *out=nullptr,*host=nullptr;
        int *proposed=nullptr,*chosen=nullptr,*picks=nullptr;  // pinned [M], pinned [M+1], device [M+1]
        int *prompt=nullptr;
        float *logits=nullptr;
        bool collect_logits=false,sampled=false;
        int limit=0;        // positions this request can reach
        std::unique_ptr<Arena> image_mem;
        B* image=nullptr;
        vector<Page> history;
        std::unique_ptr<t::Engine> engine;
        std::unique_ptr<Graph> pre,early,tail,decode,finish;
    };
    vector<Lane> lanes;
    Lane* on=nullptr;       // the lane that all calls below work on
    Lane* joint[2]{};
    void part(int k)override{on=joint[k];}
    t::Workspace w{};       // shared arrays only
    d::Model model{};
    d::Ops ops{};
    B *concat;
    float *sum,*tmp;
    d::Candidate *hits;
    int *halves;
    size_t size;
    void *scratch;
    void use(){CU(cudaSetDevice(id));}
    // External events are diagnostic only. Do not time throughput with them.
    bool profiling=false;
    vector<std::pair<const char*,cudaEvent_t>> trace;
    void clear_trace(){
        for(auto e:trace)cudaEventDestroy(e.second);
        trace.clear();
    }
    void mark(const char* next) override {
        if(!profiling)return;
        cudaEvent_t e;
        CU(cudaEventCreate(&e));
        trace.emplace_back(next,e);
        cudaStreamCaptureStatus status;
        CU(cudaStreamIsCapturing(stream,&status));
        CU(cudaEventRecordWithFlags(e,stream,status==cudaStreamCaptureStatusActive?
                                    cudaEventRecordExternal:cudaEventRecordDefault));
    }
    void stages(){
        std::map<string,float> times;
        for(size_t i=1;i<trace.size();i++){
            float ms;
            CU(cudaEventElapsedTime(&ms,trace[i-1].second,trace[i].second));
            times[trace[i-1].first]+=ms;
        }
        if(!times.empty()){
            cerr<<"stages";
            for(auto& t:times)cerr<<" "<<t.first<<"="<<t.second;
            cerr<<"\n";
        }
    }
    ~Rank(){cudaSetDevice(id);clear_trace();cudaStreamDestroy(stream);
        for(auto& x:lanes){cudaFreeHost(x.host);cudaFreeHost(x.proposed);cudaFreeHost(x.chosen);}}
    Rank(Mesh& mesh,int i,const Weights& wt,const Weights& dr,int capacity,int slots):id(i),n(mesh.nr),na(mesh.na),lanes(slots),on(lanes.data()){
        use();CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        subgroup=env("GLIMMER_SG",8);split=env("GLIMMER_SPLIT",1);tile=env("GLIMMER_TILE",0);
        tune=env("GLIMMER_TUNE",1);canonical=env("GLIMMER_CANONICAL",1);blocks=env("GLIMMER_BLOCKS",8);rsag=env("GLIMMER_RSAG",0);
        fuse_sum=n>1&&mesh.all.direct()&&env("GLIMMER_SUM_NORM",1)&&!getenv("GLIMMER_STRICT_FP32");
        // All exchanges sharing an epoch must use the same CTA geometry.
        if(fuse_sum)blocks=16;
        proposal=env("GLIMMER_PROPOSAL",n==1?3:n==2?5:7);
        require(proposal>=-1&&proposal<=15,"invalid proposal mask");
        link=mesh.large.links[id];
        full=mesh.all[id];attn=na<n?mesh.pairs[id/2][id%2]:full;
        batch=((teacher&&!env("GLIMMER_TF_WIDE",0))||sim||directed||getenv("GLIMMER_AUDIT"))?16:env("GLIMMER_PREFILL",512);
        require(batch==16||batch==64||batch==128||batch==256||batch==512,"invalid prefill width");
        if(batch>128){
            string method=getenv("GLIMMER_PP_METHOD")?getenv("GLIMMER_PP_METHOD"):"exact";
            select_method(method,env("GLIMMER_PP_TILE",0));
        }
        dp=n==1?1:env("GLIMMER_DRAFT_TP",1);
        require(dp==1||dp==2,"invalid draft TP");
        if(dp==2)draft_group=n==2?full:mesh.pairs[id/2][id%2];
        if(!control.directions.empty()){
            cfg.directions=mem.alloc<float>(control.directions.size(),control.directions.data());
            cfg.first=control.first;
            cfg.last=control.last;
            cfg.scale=control.scale;
        }
        cfg.fused=env("GLIMMER_FUSED",1);
        require(!sim||(n==1&&(sim==2||sim==4)&&(sim_attn==2||sim_attn==sim)),"invalid simulated topology");
        if(sim)partial_rows=mem.alloc<float>(sim*16*H);
        int ar=id%na,q=4096/na,kv=na==1?256:128,ff=I/n;
        if(batch>128&&capacity<=32768){
            w.decoded_k=mem.alloc<B>(size_t(capacity)*kv);
            w.decoded_v=mem.alloc<B>(size_t(capacity)*kv);
        }
        cfg.heads=32/na;cfg.ffn=ff;cfg.phase=(id*ff)%256;
        allocation=cfg.bucket=capacity;cfg.chunk=env("GLIMMER_CHUNK",256);
        mem.block=256ULL<<20;   // for the weights
        embedding=mem.weight(wt.matrices().at("model.language_model.embed_tokens"));
        head=mem.weight(wt.matrices().at("lm_head"),{id*(V/n),V/n,0,H});
        cfg.final=mem.tensor(wt,"model.language_model.norm.weight");
        for(int j=0;j<52;++j){
            string root="model.language_model.layers."+std::to_string(j)+".";
            auto proj=[&](string p,int r,int rows,int col,int k){
                return mem.weight(wt.matrices().at(root+p+"_proj"),{r,rows,col,k});
            };
            int kr=ar*2/na;
            auto& a=layers[j];
            a.q=proj("self_attn.q",ar*q,q,0,H);
            a.gate=proj("self_attn.gate",ar*q,q,0,H);
            a.k=proj("self_attn.k",kr*128,kv,0,H);
            a.v=proj("self_attn.v",kr*128,kv,0,H);
            if(sim){
                for(int r=0;r<sim_attn;r++)simulated[j][0][r]=proj("self_attn.o",0,H,r*q/sim_attn,q/sim_attn);
                for(int r=0;r<sim;r++)simulated[j][1][r]=proj("mlp.down",0,H,r*ff/sim,ff/sim);
            }else{
                a.o=proj("self_attn.o",0,H,ar*q,q);
                a.down=proj("mlp.down",0,H,id*ff,ff);
            }
            a.g=proj("mlp.gate",id*ff,ff,0,H);
            a.u=proj("mlp.up",id*ff,ff,0,H);
            auto norm=[&](string p){return mem.tensor(wt,root+p+"_layernorm.weight");};
            cfg.layers[j]={norm("input"),norm("post_attention"),norm("pre_feedforward"),norm("post_feedforward")};
        }
        auto b=[&](int k){return mem.alloc<B>(batch*k);};
        w.cursor=mem.alloc<int>(1);w.res=b(H);w.branch=b(H);w.x=b(std::max(ff,H));
        w.q=b(q);w.k=b(kv);w.v=b(kv);w.gate=b(q);w.g=b(ff);w.up=b(ff);
        w.z={mem.alloc<signed char>(batch*I),mem.alloc<half>(batch),mem.alloc<int>(batch*80),mem.alloc<float>(batch),0};

        concat=b(std::max({ff*2,q*2+kv*2,5*H}));
        sum=mem.alloc<float>(batch*H);tmp=mem.alloc<float>(batch*H);
        hits=mem.alloc<d::Candidate>(16);
        halves=mem.alloc<int>(batch*4);
        size=(batch>128?132ULL:80ULL)<<20;
        scratch=mem.alloc<char>(size);
        CU(cudaMemset(hits,0,sizeof(*hits)*16));CU(cudaMemset(w.z.amax,0,64));
        init_draft(dr);
        mem.block=0;
        require(cfg.chunk==128||cfg.chunk==256||cfg.chunk==512||cfg.chunk==1024,"attention chunk");
        // Global attention over a long context takes the rows of a 128-row
        // block in turns, so its split workspace covers only 32 of them.
        int splits=(std::max(capacity,t::ring+cfg.chunk)+cfg.chunk-1)/cfg.chunk;
        int local=(t::ring-1+2*(cfg.chunk-1))/cfg.chunk;
        int rows=capacity>32768&&batch==128?32:batch;
        size_t partials=size_t(cfg.heads)*std::max(rows*splits,batch*local);
        cfg.partials=partials;
        for(auto& x:lanes){
            CU(cudaHostAlloc(&x.host,sizeof(*x.host),cudaHostAllocDefault));
            CU(cudaHostAlloc(&x.proposed,d::M*sizeof(int),cudaHostAllocDefault));
            CU(cudaHostAlloc(&x.chosen,(d::M+1)*sizeof(int),cudaHostAllocDefault));
            x.w=w;
            for(int j=0;j<52;++j){
                size_t bytes=(j%4==3?size_t(capacity)*80:t::ring*256)*kv/128;
                x.w.keys[j]=mem.alloc<char>(bytes);x.w.values[j]=mem.alloc<char>(bytes);
            }
            x.w.state=mem.alloc<t::State>(1);x.w.taps=b(5*H);
            x.buf=mem.alloc<d::Scratch>(1);x.state=mem.alloc<d::State>(1);
            x.cache=mem.alloc<d::Cache>(5);x.out=mem.alloc<d::RoundOutput>(1);x.picks=mem.alloc<int>(d::M+1);
            x.logits=mem.alloc<float>(16*V/n);x.prompt=mem.alloc<int>(capacity);
        }
        if(capacity>32768){
            // Check each rank after packing, before allocating the split
            // workspace. Leave room for graph instantiation.
            size_t available,total;
            CU(cudaMemGetInfo(&available,&total));
            require(available>=partials*sizeof(t::Partial)+(256ULL<<20),
                    "insufficient free VRAM on rank "+std::to_string(id)+", lower --max-context");
        }
        w.partial=mem.alloc<t::Partial>(partials);
        for(auto& x:lanes)x.w.partial=w.partial;
        cerr<<"rank "<<id<<" device bytes "<<mem.bytes<<"\n";
    }
    void select_method(string method,int width){
        using Method=prefill::Method;
        const std::map<string,Method> methods={{"exact",Method::Exact},{"blocks",Method::Blocks},
            {"bf16",Method::LtBF16},{"fp16",Method::LtHalf},{"fp16f",Method::LtHalfFloat}};
        wide=std::make_unique<prefill::Linear>(methods.at(method),width);
        if(pp_rows!="exact"&&pp_rows!="a8"){
            require(pp_rows=="bf16"||pp_rows=="fp16"||pp_rows=="fp16f","invalid mix prefill");
            row_lt=std::make_unique<prefill::Linear>(methods.at(pp_rows),width);
        }
    }
    void init_draft(const Weights& dr){
        model.parts=dp;
        for(auto& [k,v]:dr.matrices()){
            if(dp==1||k=="fc")draft_weights[k]=mem.weight(v);
            else if(k.find(".o_proj")!=string::npos||k.find(".down_proj")!=string::npos)
                draft_weights[k]=mem.weight(v,{0,v.n,(id%2)*(v.k/2),v.k/2});
            else draft_weights[k]=mem.weight(v,{(id%2)*(v.n/2),v.n/2,0,v.k});
        }
        model.fc=&draft_weights.at("fc");
        auto get=[&](string k){return mem.tensor(dr,k);};
        model.hidden_norm=get("hidden_norm.weight");model.norm=get("norm.weight");
        model.selector={get("candidate_selector.hidden_projection.weight"),get("candidate_selector.predecessor_codebook"),get("candidate_selector.successor_codebook")};
        for(int j=0;j<5;++j){
            string root="layers."+std::to_string(j)+".";
            auto proj=[&](string p){return &draft_weights.at(root+p+"_proj");};
            auto norm=[&](string p){return get(root+p+".weight");};
            auto conv=[&](string p){return d::Conv{get(root+p+".kernel_projection.weight"),get(root+p+".base_kernel")};};
            model.layers[j]={proj("self_attn.q"),proj("self_attn.k"),proj("self_attn.v"),proj("self_attn.o"),
                proj("mlp.gate"),proj("mlp.up"),proj("mlp.down"),norm("input_layernorm"),norm("post_attention_layernorm"),
                norm("self_attn.q_norm"),norm("self_attn.k_norm"),conv("attention_conv"),conv("mlp_conv")};
        }
        ops={this,dlinear,embed,dhead,verify,publish,l::conv_projection};
        if(env("GLIMMER_DRAFT_FUSE",1))ops.project_pair=project_pair;
    }

    void run(l::Job& j,cudaStream_t st,bool draft=false){
        j.subgroup=subgroup;
        if(j.head==l::Head::none){
            j.tile=tile;
            if(j.w[0].l.n<=6656)j.split=std::min(split,j.w[0].l.groups());
            if(tune){
                int width=0;for(int i=0;i<j.count;i++)width+=j.w[i].l.n;
                j.split=std::min(j.w[0].l.groups(),width>=16000?1:width>=8000?4:width>=3600&&j.w[0].l.k==H?4:8);
                // Keep the panel kernel for full A8 down. Compact K quarters
                // preserve the same reduction tree across TP sizes.
                if(!tile&&j.a.a&&j.m==16&&j.w[0].l.k==I)j.tile=16;
                if(!j.a.a&&width==H&&j.w[0].l.k>=4992&&j.w[0].l.k<=I)j.split=2;
                if(fast_draft&&draft&&((width==H&&j.w[0].l.k==4096/dp)||width==I/2))
                    j.split=2;
                if(canonical&&j.a.a){
                    if(j.count==4)j.split=4;
                    if(j.count==2)j.split=1;
                    if(j.count==1&&j.w[0].l.n==H){
                        int k=j.w[0].l.k;
                        j.split=k>=4992?k/4992:k/1024;
                        j.quarters=j.split>1;j.half_sums=halves;
                    }
                }
                j.compact=j.a.a!=nullptr&&j.split>1;
            }
        }
        if(j.m>128){
            auto& path=row_lt&&!draft&&mode==mixed&&j.x?row_lt:wide;
            CU(path->run(j,scratch,size,st,draft));
        }
        else CU(l::launch(j,scratch,size,st));
    }
    bool fused(int m)const{return m==16&&fuse_sum&&wire==c::Wire::BF16;}
    bool sum_norm(t::Op op,int m,t::Workspace& z,const B* post,const B* pre,
                  t::Quant quant,bool final,cudaStream_t st)override{
        if(!fused(m))return false;
        mark("comm");
        CU(c::sum_norm(op==t::Op::o?attn:full,tmp,{z.res,z.x,post,pre,quant,final},st));
        mark("verify");
        return true;
    }
    void maximum(t::Op op,int m,float *a,cudaStream_t st)override{
        mark("comm");
        for(int i=0;i<m;i+=128)c::amax(op==t::Op::o?attn:full,a+i,a+i,st,std::min(m,128));
        mark("verify");
    }
    void project(t::Op op,int i,int m,int width,t::Workspace& z,cudaStream_t st)override{
        bool row=op==t::Op::o||op==t::Op::down;
        if(m>128&&profiling)mark(op==t::Op::o?"o":op==t::Op::down?"down":op==t::Op::qkvg?"qkvg":op==t::Op::gate_up?"gate_up":"head");
        if(op==t::Op::head&&skip_head)return;
        if(op==t::Op::head&&head_rows)m=head_rows;
        l::Job j;j.m=m;
        if(mode==int8||(mode==mixed&&(!row||(cfg.wide_a8&&m>128))))j.a={z.z.a,z.z.scale,z.z.sum};
        else{
            if(mode==qad)qdq<<<dim3(width/128,m),128,0,st>>>(z.z,z.x,width);
            j.x=z.x;
        }
        if(op==t::Op::head){
            if(m>16){
                if(j.a.a){
                    j.a.a+=(m-16)*H;
                    j.a.scale+=m-16;
                    j.a.sums+=(m-16)*(H/256);
                }else j.x+=(m-16)*H;
                j.m=m=16;
            }
            mark("head");j.w[0]=head;j.base_id=id*head.l.n;
            if(m>=3){
                // Sampled requests read every verified row's soft-capped scores.
                if(teacher||save||on->collect_logits)j.out=on->logits;
                j.head=l::Head::greedy;j.top=reinterpret_cast<l::Hit*>(hits);
                run(j,st);
            }else{
                j.out=on->logits;run(j,st);
                greedy<<<m,1024,0,st>>>(on->logits,hits,head.l.n,j.base_id);
                if(on->collect_logits)softcap<<<(m*head.l.n+255)/256,256,0,st>>>(on->logits,m*head.l.n);
            }
            if(n>1){mark("comm");c::merge(full,hits,hits,false,st);}
            mark("commit");
            get_ids<<<1,m,0,st>>>(hits,on->buf->target);
            return;
        }
        auto& a=layers[i];
        if(row&&sim){
            int down=op==t::Op::down,ranks=down?sim:sim_attn,k=width/ranks;
            for(int r=0;r<ranks;r++){
                CU(cudaMemcpy2DAsync(concat,k*sizeof(B),z.x+r*k,width*sizeof(B),
                                     k*sizeof(B),m,cudaMemcpyDeviceToDevice,st));
                l::Job part;part.m=m;part.w[0]=simulated[i][down][r];part.x=concat;
                part.out=partial_rows+r*m*H;
                run(part,st);
            }
            fold_shards<<<m*H/256,256,0,st>>>(partial_rows,z.branch,m*H,ranks,wire==c::Wire::BF16);
        }else if(row){
            j.w[0]=op==t::Op::o?a.o:a.down;
            if(m<3&&mode==mixed){
                // Match the M16 BF16 MMA reduction order for the serial oracle.
                CU(cudaMemsetAsync(z.x+m*width,0,(16-m)*width*sizeof(B),st));
                j.m=16;
            }
            if(n==1){j.rounded=z.branch;run(j,st);}
            else{
                j.out=tmp;run(j,st);
                // The down branch must restore the x/g swap before sum_norm.
                if(fused(m))return;
                mark("comm");
                if(m>128&&link.size&&(op!=t::Op::o||n==na)){
                    CU(prefill::sum(link,tmp,sum,z.branch,m,wire==c::Wire::BF16,env("GLIMMER_PP_CTAS",12),st));
                    mark("verify");
                    return;
                }
                for(int r=0;r<m;r+=128)
                    CU(c::sum(op==t::Op::o?attn:full,tmp+r*H,sum+r*H,std::min(128,m)*H,wire,
                              m>128?env("GLIMMER_PP_RSAG",1):rsag,blocks,256,st));
                mark("verify");branch<<<m*H/256,256,0,st>>>(sum,z.branch);
            }
        }else if(op==t::Op::qkvg){
            j.count=4;j.w[0]=a.q;j.w[1]=a.k;j.w[2]=a.v;j.w[3]=a.gate;
            if(cfg.fused){
                j.direct[0]=z.q;j.direct[1]=z.k;j.direct[2]=z.v;j.direct[3]=z.gate;
                run(j,st);
            }else{
                j.rounded=concat;run(j,st);
                unpack<<<dim3((a.q.l.n+a.k.l.n)/128,m),256,0,st>>>(concat,z.q,z.k,z.v,z.gate,a.q.l.n,a.k.l.n);
            }
        }else if(cfg.fused&&m>=3){
            j.count=2;j.w[0]=a.g;j.w[1]=a.u;j.rounded=z.g;
            j.swiglu=true;j.single_silu=env("GLIMMER_SINGLE_SILU",1);
            run(j,st);
        }else{
            j.count=2;j.w[0]=a.g;j.w[1]=a.u;j.rounded=concat;
            run(j,st);
            unpack<<<dim3(a.g.l.n/128,m),256,0,st>>>(concat,z.g,nullptr,nullptr,z.up,a.g.l.n,0);
        }
    }
    static cudaError_t project_pair(void* u,const d::Layer& layer,d::Scratch* b,bool qkv,cudaStream_t st){
        auto& r=*static_cast<Rank*>(u);
        auto weight=[](const void* h){return *static_cast<const l::Weight*>(h);};
        l::Job j;
        j.x=b->prepared;
        if(qkv){
            j.count=3;j.split=8;j.q_split=4*r.dp;
            j.w[0]=weight(layer.q);j.w[1]=weight(layer.k);j.w[2]=weight(layer.v);
            j.direct[0]=b->q;j.direct[1]=b->k;j.direct[2]=b->v;
        }else{
            j.count=2;j.split=r.dp;j.swiglu=true;j.single_silu=false;
            j.w[0]=weight(layer.gate);j.w[1]=weight(layer.up);j.rounded=b->gate;
        }
        return l::launch(j,r.scratch,r.size,st);
    }
    static cudaError_t dlinear(void *u,const void *wt,const B *x,B *y,int m,int n,int k,cudaStream_t st){
        auto& r=*(Rank*)u;
        l::Job j;j.x=x;j.rounded=y;j.m=m;j.w[0]=*(const l::Weight*)wt;
        if(j.w[0].l.n!=n||j.w[0].l.k!=k)return cudaErrorInvalidValue;
        // Split O and down over the two matching ranks. The tap
        // projection shares their output width but stays replicated.
        if(r.dp==2&&n==H&&k!=5*H){
            j.rounded=nullptr;j.out=r.tmp;
            r.run(j,st,true);
            r.mark("comm");CU(c::sum(r.draft_group,r.tmp,r.sum,m*H,r.wire,false,r.blocks,256,st));
            r.mark("draft");branch<<<m*H/256,256,0,st>>>(r.sum,y);
        }else r.run(j,st,true);
        return cudaGetLastError();
    }
    static cudaError_t embed(void *u,const int *ids,B *y,cudaStream_t st){
        lookup<<<16,512,0,st>>>(((Rank*)u)->embedding,ids,y,nullptr,env("GLIMMER_DRAFT_RAW",1));
        return cudaGetLastError();
    }
    static cudaError_t dhead(void *u,const B *x,d::Candidate *y,cudaStream_t st){
        auto& r=*(Rank*)u;
        r.mark("head");l::Job j;j.x=x+H;j.m=15;j.w[0]=r.head;j.head=l::Head::draft16;
        j.base_id=r.head.l.n*r.id;j.top=reinterpret_cast<l::Hit*>(y);
        r.run(j,st);
        if(r.n>1){r.mark("comm");c::merge(r.full,y,y,true,st);}
        r.mark("draft");
        return cudaGetLastError();
    }
    static cudaError_t verify(void *u,const d::State*,const int *ids,int*,B*,cudaStream_t st){
        auto& r=*(Rank*)u;
        lookup<<<16,512,0,st>>>(r.embedding,ids,r.w.res,nullptr);
        r.on->engine->shadow(16,st);return cudaGetLastError();
    }
    static cudaError_t publish(void *u,const d::State *s,cudaStream_t st){
        ((Rank*)u)->on->engine->commit(&s->commit_k,st);return cudaGetLastError();
    }
    void prefill(int rows,bool last,bool with_draft,int pad=0){
        lookup<<<rows,512,0,stream>>>(embedding,on->prompt,w.res,on->w.state);
        if(on->image)scatter_image<<<rows,512,0,stream>>>(on->prompt,on->w.state,on->image,w.res);
        skip_head=!last||directed;
        head_rows=rows-pad;
        on->engine->shadow(rows,stream);on->engine->commit(rows-pad-1,stream);
        head_rows=0;
        skip_head=false;
        if(directed&&last)teacher_ids<<<1,16,0,stream>>>(on->state,on->prompt,on->buf->target);
        advance_prompt<<<1,1,0,stream>>>(on->state,rows,last?on->buf->target:nullptr);
        mark("fc_kv");
        if(with_draft&&rows>16)
            CU(d::prefix(model,ops,on->state,on->w.taps,on->cache,rows,concat,w.branch,w.x,w.g,w.up,stream));
        else if(!last&&with_draft)CU(d::append(model,ops,on->state,on->w.taps,on->cache,on->buf,stream));
        if(pad)trim_prefix<<<dim3(pad,5),256,0,stream>>>(on->state,on->cache,on->w.state,pad,with_draft);
        CU(cudaGetLastError());
    }
    void propose(){
        if(proposal<0){
            CU(d::append(model,ops,on->state,on->w.taps,on->cache,on->buf,stream));
            CU(d::draft16(model,ops,on->state,on->cache,on->buf,stream));
        }else{
            d::Proposal plan{static_cast<float*>(scratch),dp==2?&draft_group:nullptr,
                             bool(proposal&1),bool(proposal&2),bool(proposal&4),bool(proposal&8)};
            CU(d::propose(model,ops,on->state,on->w.taps,on->cache,on->buf,plan,stream));
        }
        mark("verify");
    }
    // Draft 16 rows and run the target over them without committing.
    void propose_verify(){
        propose();
        if(directed){
            // Acceptance on a fixed trajectory. Every row that can be
            // committed has the same input as the proposal. No LM head.
            lookup<<<16,512,0,stream>>>(embedding,on->prompt,w.res,on->w.state);
            skip_head=true;on->engine->shadow(16,stream);skip_head=false;
            teacher_ids<<<1,16,0,stream>>>(on->state,on->prompt,on->buf->target);
        }else CU(verify(this,on->state,on->buf->ids,on->buf->target,on->w.taps,stream));
    }
    void round(bool serial){
        mark(serial?"verify":"draft");
        if(serial){
            lookup<<<1,512,0,stream>>>(embedding,&on->state->anchor,w.res,nullptr);
            on->engine->shadow(1,stream);on->engine->commit(0,stream);
            advance_serial<<<1,1,0,stream>>>(on->state,on->buf->target,on->out);
        }else{
            propose_verify();
            commit_drafted();
        }
        CU(cudaGetLastError());
        CU(cudaMemcpyAsync(on->host,on->out,sizeof(*on->out),cudaMemcpyDeviceToHost,stream));
        mark("end");
    }
    void commit_drafted(){
        d::commit(on->state,on->buf->ids,on->buf->target,on->out,stream);
        CU(publish(this,on->state,stream));
    }
    // One drafted round for two lanes. The target reads its weights once for
    // both; drafts, attention, heads and commits stay per lane.
    void round_joint(Lane& a,Lane& b){
        joint[0]=&a;joint[1]=&b;
        for(auto x:joint){on=x;mark("draft");propose();}
        for(int k=0;k<2;k++)
            lookup<<<16,512,0,stream>>>(embedding,joint[k]->buf->ids,w.res+k*16*H,nullptr);
        t::Engine::shadow(*a.engine,*b.engine,stream);
        for(auto x:joint){
            on=x;
            if(!x->sampled)commit_drafted();
            CU(cudaGetLastError());
            if(x->sampled)CU(cudaMemcpyAsync(x->proposed,x->buf->ids,d::M*sizeof(int),cudaMemcpyDeviceToHost,stream));
            else CU(cudaMemcpyAsync(x->host,x->out,sizeof(*x->out),cudaMemcpyDeviceToHost,stream));
        }
        mark("end");
    }
    // Sampled speculation, first graph: proposal, verify and the drafted IDs.
    void sampled_verify(){
        mark("draft");
        propose_verify();
        CU(cudaGetLastError());
        CU(cudaMemcpyAsync(on->proposed,on->buf->ids,d::M*sizeof(int),cudaMemcpyDeviceToHost,stream));
        mark("end");
    }
    // Second graph: commit the host's picks, already copied to picks.
    void sampled_commit(){
        advance_sampled<<<1,1,0,stream>>>(on->state,on->picks,on->out);
        CU(publish(this,on->state,stream));
        CU(cudaGetLastError());
        CU(cudaMemcpyAsync(on->host,on->out,sizeof(*on->out),cudaMemcpyDeviceToHost,stream));
    }
    // The first `on_card` cached rows are already in the global KV.
    void reset(const vector<int>& ids,int tokens,string precision,string wire_name,int cached=0,int on_card=0){
        use();
        if(precision=="a8")mode=int8;
        else if(precision=="mix")mode=mixed;
        else if(precision=="a16")mode=bf16;
        else if(precision=="qad")mode=qad;
        else throw std::runtime_error("bad precision");
        require(wire_name=="fp32"||wire_name=="bf16","bad wire");
        wire=wire_name=="bf16"?c::Wire::BF16:c::Wire::FP32;
        require(!sim||mode==mixed,"simulated TP requires mix");
        on->limit=allocation;
        if(!teacher&&env("GLIMMER_BUCKETS",1))
            on->limit=std::min(allocation,int(ids.size())+tokens+16);
        cfg.wide_a8=mode==mixed&&pp_rows=="a8";
        cfg.no_quant=mode==bf16;cfg.no_row_quant=mode==mixed||mode==bf16;
        reach(on->limit);
        d::State init{0,cached,0,tokens-1,0,0};
        CU(cudaMemcpy(on->state,&init,sizeof(init),cudaMemcpyHostToDevice));
        t::State target{cached,0,0,0};
        CU(cudaMemcpy(on->w.state,&target,sizeof(target),cudaMemcpyHostToDevice));
        if(cached)transfer(std::max(0,cached-d::W),cached,true,true,false);
        if(on_card<cached)transfer(on_card,cached,true,false,true);
        if(save)CU(cudaMemset(on->cache,0,5*sizeof(d::Cache)));
        CU(cudaMemcpy(on->prompt+cached,ids.data()+cached,(ids.size()-cached)*4,cudaMemcpyHostToDevice));
        CU(cudaDeviceSynchronize());
        on->pre.reset();on->early.reset();on->tail.reset();on->decode.reset();on->finish.reset();clear_trace();
    }
    // Graphs captured from here on cover positions below `positions`.
    void reach(int positions){
        cfg.bucket=positions;
        on->engine=std::make_unique<t::Engine>(cfg,on->w,*this);
    }
    template<class Fn> void capture(std::unique_ptr<Graph>& g,Fn fn){
        use();g=std::make_unique<Graph>();
        CU(g->capture(stream,[&](cudaStream_t){fn();return cudaGetLastError();}));
    }
    void sync(){use();CU(cudaStreamSynchronize(stream));}
    int anchor(){
        use();int v;
        CU(cudaMemcpy(&v,&on->state->anchor,4,cudaMemcpyDeviceToHost));return v;
    }
    void validate(int expected){
        use();t::State a;d::State b;
        CU(cudaMemcpy(&a,on->w.state,sizeof(a),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(&b,on->state,sizeof(b),cudaMemcpyDeviceToHost));
        require(!a.error&&!a.pending&&a.pos==b.pos&&b.pos==expected,"commit state mismatch");
    }
};
#include "prefill_bench.cuh"
struct Case {
    string topology,mode,precision,wire,path;
    int tokens;
    vector<int> ids;
    int width=0,pp_tile=0;
    string pp_method;
    void load(){
        require(tokens>=2&&tokens<=16384,"invalid output limit");
        require(topology=="1"||topology=="2"||topology=="4"||topology=="hybrid","invalid topology");
        require(mode=="serial"||mode=="graph"||(mode=="eager"&&topology=="1"),"invalid mode");
        std::ifstream f(path);require(bool(f),"missing prompt "+path);
        string text((std::istreambuf_iterator<char>(f)),{});
        for(char& c:text)if(c=='['||c==']'||c==',')c=' ';
        std::istringstream ss(text);int v;
        while(ss>>v){require(v>=0&&v<V,"invalid ID");ids.push_back(v);}
        require(ss.eof()&&!ids.empty()&&ids.size()+tokens+16<=131072,"invalid ID array");
    }
};
struct Session {
    Mesh mesh;
    vector<std::unique_ptr<Rank>> ranks;
    Conversations parked;
    std::mutex output;
    // One whole line. The input thread answers too.
    void say(const string& line){
        std::lock_guard<std::mutex> lock(output);
        cout<<line<<std::endl;
    }
    Session(int n,bool hybrid,const Weights& wt,const Weights& dr,int cap,int slots=1):mesh(n,hybrid),
        parked(size_t(std::max(0,env("GLIMMER_PARK_MIB",32768)))<<20,slots){
        for(int r=0;r<n;r++)ranks.emplace_back(std::make_unique<Rank>(mesh,r,wt,dr,cap,slots));
    }
    template<class F> void each(F fn){
        if(mesh.nr==1){ranks[0]->use();fn(*ranks[0]);return;}
        std::exception_ptr errors[4];
        int nr=mesh.nr;
        #pragma omp parallel for num_threads(nr) schedule(static,1)
        for(int i=0;i<nr;++i){
            try{ranks[i]->use();fn(*ranks[i]);}
            catch(...){errors[i]=std::current_exception();}
        }
        for(auto& e:errors)if(e)std::rethrow_exception(e);
    }
    void sync(){each([](Rank& r){r.sync();});}
    // Diagnostic capture only. Never insert host reads into a replay graph.
    template<class T> void dump(std::ofstream& f,const T *ptr,size_t n){
        vector<T> tmp(n);
        CU(cudaMemcpy(tmp.data(),ptr,sizeof(T)*n,cudaMemcpyDeviceToHost));
        f.write(reinterpret_cast<const char*>(tmp.data()),sizeof(T)*n);
    }
    void force(const Case& test){
        require(test.mode=="graph","teacher requires graph");
        auto& r=*ranks.front();
        int total=int(test.ids.size())-1,begin=total-test.tokens;
        require(begin>=0,"expected prompt plus continuation IDs");
        auto ids=test.ids;
        int prompt=begin+1,width=r.batch;
        while(width>128&&width>prompt)width/=2;
        int first=width>128?prompt:0;
        ids.resize(first+(total-first+15)/16*16,200018);
        each([&](Rank& a){a.reset(ids,test.tokens,test.precision,test.wire);});
        std::filesystem::path name=std::filesystem::path(test.path).stem();
        std::string tag=test.precision;
        if(mesh.nr>1)tag+="_"+test.topology+"_"+test.wire;
        if(r.sim)tag+=std::to_string(r.sim)+"a"+std::to_string(r.sim_attn)+test.wire;
        std::ofstream dst(std::filesystem::path(getenv("GLIMMER_TEACHER"))/
                          (name.string()+"."+tag+".f32"),std::ios::binary);
        require(dst.good(),"teacher output directory");
        each([](Rank& a){
            a.capture(a.on->pre,[&]{a.prefill(16,false,false);});
            a.capture(a.on->decode,[&]{a.prefill(16,true,false);});
        });
        std::vector<float> data(16*V);
        int written=0;
        auto write_rows=[&](int start,int count){
            each([&](Rank& a){
                int width=V/a.n;
                CU(cudaMemcpy2DAsync(data.data()+a.id*width,V*4,a.on->logits+start*width,width*4,
                                     width*4,count,cudaMemcpyDeviceToHost,a.stream));
                a.sync();
            });
            dst.write((char*)data.data(),count*V*4);
            written+=count;
        };
        if(first){
            // Mirror free prefill, including the final wide block on aligned
            // prompts. Causal shadow rows beyond prompt are never committed.
            int chunks=(prompt-1)/width,last=prompt-chunks*width;
            int pad=last>64&&last<128&&prompt+128-last<=std::min({d::W,r.allocation,int(ids.size())})
                    &&env("GLIMMER_PP_PAD",1)?128-last:0;
            int tail=last==width||pad?0:(last-1)/16;
            last-=16*tail;
            if(chunks)each([&](Rank& a){a.capture(a.on->early,[&]{a.prefill(width,false,false);});});
            for(int i=0;i<chunks+tail;i++)
                each([&](Rank& a){CU((i<chunks?a.on->early:a.on->pre)->replay(a.stream));});
            each([&](Rank& a){a.prefill(last+pad,true,false,pad);});
            write_rows(std::min(16,last)-1,1);
        }
        for(int i=first;i<total;i+=16){
            bool score=i+16>begin;
            each([&](Rank& a){CU((score?a.on->decode:a.on->pre)->replay(a.stream));});
            if(!score)continue;
            int start=std::max(0,begin-i);
            write_rows(start,std::min(16,total-i)-start);
        }
        dst.close();each([&](Rank& a){a.validate(ids.size());});mesh.verify();
        require(dst.good()&&written==test.tokens,"teacher output size");
        cout<<name<<" "<<tag<<" rows="<<written<<std::endl;
    }
    // One request, or one case of a plan, on one lane. `open`, each `prompt`
    // step and each round leave the shared workspace free, so two turns can
    // alternate. What runs in between never changes a turn's output.
    struct Turn {
        enum Phase {prompting,decoding,finished};
        Session& s;
        const int lane;
        Case test;
        std::unique_ptr<Options> options;   // none for a plan case
        uint64_t id=0;                      // echoed in every line when tagged
        bool tagged=false;
        Phase phase=prompting;
        bool waiting=false;                 // for the client's reply to a delta
        bool stopped=false;                 // by the client

        bool resident,sampling,directed,serial,graph,spec,images,keep=true,ended=false;
        const char* audit;
        int cached=0,p,batch,chunks,last,pad,tail,early,limit,live,saved,chunk=0,rounds=0;
        int reached=0,captured=0;   // positions covered by the engine and the solo graph
        vector<int> input,ids;
        double origin,begin,started;
        std::string path;
        std::ofstream trace;
        vector<float> scores;

        Turn(Session& s,int lane,Case test,std::unique_ptr<Options> options={}):
            s(s),lane(lane),test(std::move(test)),options(std::move(options)){}
        template<class F> void each(F fn){
            s.each([&](Rank& r){r.on=&r.lanes[lane];fn(r);});
        }
        Rank& first_rank(){
            auto& r=*s.ranks[0];
            r.on=&r.lanes[lane];
            return r;
        }
        void open(){
            resident=bool(options);
            sampling=resident&&options->temperature>0;
            audit=resident?getenv("GLIMMER_STDIO_LOGITS"):nullptr;
            int on_card=0;
            if(resident){
                auto found=s.parked.open(lane,test.ids,options->image,options->reuse);
                cached=found.cached;on_card=found.on_card;
                for(size_t i=0;i<s.ranks.size();i++)
                    s.ranks[i]->lanes[lane].history=found.pages.empty()?vector<Rank::Page>{}:std::move(found.pages[i]);
            }
            restored=cached-on_card;
            directed=s.ranks.front()->directed;
            require(!directed||(s.mesh.nr==1&&test.mode=="graph"&&int(test.ids.size())>test.tokens),"invalid acceptance replay");
            require(!env("GLIMMER_PROFILE",0)||!env("GLIMMER_PP_PROFILE",0),"select one profiler");
            serial=test.mode=="serial";graph=test.mode!="eager";
            // Sampled requests on the drafted graph: sample each verified row exactly as serial would.
            spec=sampling&&!serial;
            require(!spec||graph,"sampled speculation needs graph mode");
            p=int(test.ids.size())-(directed?test.tokens:0);batch=s.ranks[0]->batch;
            if(!directed)batch=std::min(batch,test.width?test.width:env("GLIMMER_PP_LIMIT",batch));
            if(!test.pp_method.empty())each([&](Rank& r){
                require(batch>128,"method override needs wide batch");
                r.select_method(test.pp_method,test.pp_tile);
            });
            require(batch==16||batch==64||batch==128||batch==256||batch==512,"prefill limit");
            int suffix=p-cached;
            while(batch>128&&suffix<batch)batch/=2;
            chunks=(suffix-1)/batch;last=suffix-chunks*batch;
            // Pack a short ragged tail into one causal 128-row block. Never
            // overwrite a live draft-ring slot by speculatively padding it.
            pad=batch>128&&last>64&&last<128&&p+128-last<=std::min(d::W,s.ranks[0]->allocation)
                    &&env("GLIMMER_PP_PAD",1)?128-last:0;
            tail=last==batch||pad?0:(last-1)/16;
            last-=16*tail;
            early=(!resident&&!serial&&!getenv("GLIMMER_AUDIT")&&!env("GLIMMER_NO_DRAFT_SKIP",0))?std::max(0,(p-d::W)/batch):0;
            input=test.ids;
            if(pad)input.resize(input.size()+pad,200018);
            if(directed)input.resize(input.size()+16,200018);
            cerr<<"case "<<test.topology<<" "<<test.mode<<" "<<test.precision<<" "<<test.wire<<" "<<test.path<<" p="<<p<<"\n";
            origin=now();
            images=resident&&options->image_rows&&
                std::any_of(input.begin()+cached,input.end(),[](int id){return id<0;});
            each([&](Rank& r){
                r.on->collect_logits=sampling||audit;
                r.on->sampled=spec;
                r.reset(input,test.tokens,test.precision,test.wire,cached,on_card);
                r.on->image_mem.reset();
                r.on->image=nullptr;
                if(images){
                    r.on->image_mem=std::make_unique<Arena>();
                    r.on->image=r.on->image_mem->template alloc<B>(size_t(batch)*H);
                }
            });
            // Compile only the partitions reachable in the current interval.
            // Shrinking the grid does not change split boundaries or cache indices.
            limit=s.ranks[0]->lanes[lane].limit;
            live=bucket(p+16);
            each([&](Rank& r){
                if(early)r.capture(r.on->early,[&]{r.prefill(batch,false,false);});
                if(chunks>early)r.capture(r.on->pre,[&]{r.prefill(batch,false,resident||!serial);});
                if(tail)r.capture(r.on->tail,[&]{r.prefill(16,false,resident||!serial);});
            });
            if(graph)capture_round();
            if(const char* path=getenv("GLIMMER_AUDIT")){
                require(s.mesh.nr==1&&!serial,"draft audit needs a single draft rank");
                trace.exceptions(std::ios::badbit|std::ios::failbit);
                trace.open(std::filesystem::path(path)/(std::filesystem::path(test.path).stem().string()+".bin"),std::ios::binary);
            }
            begin=now();
            if(s.mesh.nr>1)cerr<<"captured; prefill "<<chunks<<" full chunks + "<<last<<" rows\n";
            saved=cached;
        }
        int bucket(int need)const{
            if(!graph||directed||!env("GLIMMER_BUCKETS",1))return limit;
            return std::min(limit,need<=512?512:need<=1024?1024:need<=2048?2048:limit);
        }
        void reach(){
            if(reached==live)return;
            each([&](Rank& r){r.reach(live);});
            reached=live;
        }
        void capture_round(){
            reach();
            each([&](Rank& r){
                r.clear_trace();
                r.profiling=env("GLIMMER_PROFILE",0)>(r.id?1:0);
                if(spec){
                    r.capture(r.on->decode,[&]{r.sampled_verify();});
                    r.capture(r.on->finish,[&]{r.sampled_commit();});
                }else r.capture(r.on->decode,[&]{r.round(serial);});
                r.profiling=false;
            });
            captured=live;
        }
        // The rows stay in host memory; upload the ones the next chunk reads.
        // On the rank's stream: ordered after the previous chunk's reads and before this one's.
        void load_images(int start,int rows){
            if(!images)return;
            for(int i=start;i<start+rows;){
                if(input[i]>=0){++i;continue;}
                int first=i;
                while(i<start+rows&&input[i]<0)++i;
                each([&](Rank& r){
                    CU(cudaMemcpyAsync(r.on->image+size_t(first-start)*H,options->image.data()+size_t(-1-input[first])*H,
                                       size_t(i-first)*H*2,cudaMemcpyHostToDevice,r.stream));
                });
            }
        }
        void capture_taps(){
            if(trace.is_open()){
                s.sync();
                s.dump(trace,first_rank().on->w.taps,5*16*H);
            }
        }
        // All supported widths divide the draft window. Copy each
        // complete window before the next chunk can wrap over it.
        void snapshot(int end){
            // Synchronize all ranks before any blocking host copy.
            s.sync();
            while(keep){
                size_t need=0;
                Conversations::Pages active;
                for(auto& r:s.ranks){
                    r->on=&r->lanes[lane];
                    need+=r->new_pages(saved,end)*r->page_bytes();
                    for(auto& x:r->lanes)active.push_back(x.history);
                }
                s.parked.trim(active,need,s.ranks[0]->page_bytes());
                active.clear();
                try{
                    each([&](Rank& r){r.transfer(saved,end,false);});
                    break;
                }catch(const std::bad_alloc&){
                    // Host memory is short: give up other conversations first,
                    // then this one's reuse. The request itself goes on.
                    if(!s.parked.drop_oldest())keep=false;
                }
            }
            saved=end;
        }
        // The first `rows` rows of the prompt become a parked conversation.
        void park(int rows){
            snapshot(rows);
            vector<vector<Rank::Page>> pages;
            for(auto& r:s.ranks){
                auto& history=r->lanes[lane].history;
                if(keep)pages.push_back(std::move(history));
                history.clear();
            }
            s.parked.close(lane,{test.ids.begin(),test.ids.begin()+rows},std::move(options->image),std::move(pages));
        }
        // One block of the prompt. The last one also gives the first token.
        void prompt(){
            if(chunk<chunks+tail){
                int i=chunk++;
                load_images(cached+std::min(i,chunks)*batch+std::max(0,i-chunks)*16,i<chunks?batch:16);
                each([&](Rank& r){CU((i<early?r.on->early:i<chunks?r.on->pre:r.on->tail)->replay(r.stream));});
                capture_taps();
                int end=cached+std::min(i+1,chunks)*batch+std::max(0,i+1-chunks)*16;
                if(resident&&end-saved==d::W)snapshot(end);
                if(resident||i==0||i%8==7){s.sync();if(!i)s.mesh.verify();}
                if(stopped){
                    // What has been read stays useful for a retry.
                    park(end);
                    started=now();
                    report();
                }
                return;
            }
            s.sync();
            reach();
            load_images(p-last,last);
            each([&](Rank& r){
                r.profiling=!r.id&&env("GLIMMER_PP_PROFILE",0);
                r.mark("verify");r.prefill(last+pad,true,resident||!serial,pad);
                // Short tails normally enter the draft ring only in the next
                // proposal. Materialize them even for a one-token response.
                if(resident&&last+pad<=16)
                    CU(d::append(r.model,r.ops,r.on->state,r.on->w.taps,r.on->cache,r.on->buf,r.stream));
                r.mark("end");
                if(r.profiling){r.sync();r.stages();r.clear_trace();}
                r.profiling=false;
            });
            s.sync();
            capture_taps();
            if(s.mesh.nr>1)cerr<<"prefill complete\n";
            if(resident)park(p);
            int first=first_rank().anchor();
            each([&](Rank& r){require(r.anchor()==first,"TP anchor disagreement");});
            s.mesh.verify();
            started=now();
            if(const char *dir=s.ranks[0]->save){
                path=(std::filesystem::path(dir)/std::filesystem::path(test.path).stem()).string()
                     +"."+test.topology+"."+test.precision+"."+test.wire;
                if(test.width)path+="."+std::to_string(test.width)+test.pp_method+std::to_string(test.pp_tile);
                std::ofstream f(path+".f32",std::ios::binary);
                require(f.good(),"prefill save directory");
                for(auto& a:s.ranks){
                    a->use();
                    int width=V/a->n;
                    s.dump(f,a->lanes[lane].logits+(std::min(16,last)-1)*width,width);
                }
                f.close();require(f.good(),"prefill output");
            }
            first=select(std::min(16,last)-1,first);
            ids={first};
            phase=decoding;
            emit(&first,1);
        }
        void gather(int row){
            scores.resize(V);
            each([&](Rank& r){
                int width=V/r.n;
                CU(cudaMemcpy(scores.data()+r.id*width,r.on->logits+row*width,
                              width*sizeof(float),cudaMemcpyDeviceToHost));
            });
        }
        int select(int row,int greedy_id){
            if(!sampling&&!(audit&&scores.empty()))return greedy_id;
            gather(row);
            if(audit&&!sampling){
                std::ofstream f(audit,std::ios::binary|std::ios::app);
                f.write(reinterpret_cast<char*>(scores.data()),V*sizeof(float));
                require(f.good(),"logit output");
            }
            if(!sampling)return greedy_id;
            int selected=options->sample(scores);
            each([&](Rank& r){
                CU(cudaMemcpyAsync(&r.on->state->anchor,&selected,sizeof(int),cudaMemcpyHostToDevice,r.stream));
                r.sync();
            });
            return selected;
        }
        std::string tag()const{return tagged?"\"id\":"+std::to_string(id)+",":"";}
        void emit(const int* data,int count){
            if(!resident||!options->stream)return;
            std::ostringstream line;
            line<<"{"<<tag()<<"\"delta\":[";
            for(int i=0;i<count;i++)line<<(i?",":"")<<data[i];
            line<<"]}";
            waiting=options->feedback;
            s.say(line.str());
        }
        // Joint rounds need the drafted graph and no per-round diagnostics.
        bool shares()const{return graph&&!serial&&!directed&&!trace.is_open()&&!env("GLIMMER_PROFILE",0);}
        bool more()const{
            return !stopped&&!ended&&int(ids.size())<test.tokens&&ids.back()!=200001&&ids.back()!=200008;
        }
        void grow(){
            int need=p+int(ids.size())-1+(serial?1:16);
            if(need>live){
                live=bucket(need);
                require(live>=need,"decode capacity");
            }
        }
        void round(){
            grow();
            if(graph&&captured!=live)capture_round();
            each([&](Rank& r){if(graph)CU(r.on->decode->replay(r.stream));else r.round(false);});
            s.sync();
            complete();
        }
        // Host half of a round: sample, check and send the new tokens.
        void complete(){
            auto& lead=*first_rank().on;
            if(spec){
                // Row i scores the token after anchor and drafts 1..i. Sample
                // rows in order, one draw each, while the sample equals the
                // draft. Stop at EOS or the output budget like the serial loop.
                const int* draft=lead.proposed;
                for(auto& r:s.ranks)require(std::equal(draft,draft+d::M,r->lanes[lane].proposed),"TP draft mismatch");
                int room=test.tokens-int(ids.size()),count=0;
                int picked[d::M];
                while(true){
                    gather(count);
                    int v=picked[count++]=options->sample(scores);
                    if(v==200001||v==200008||count==room||count==d::M||v!=draft[count])break;
                }
                each([&](Rank& r){
                    r.on->chosen[0]=count;
                    std::copy(picked,picked+count,r.on->chosen+1);
                    CU(cudaMemcpyAsync(r.on->picks,r.on->chosen,(count+1)*sizeof(int),cudaMemcpyHostToDevice,r.stream));
                    CU(r.on->finish->replay(r.stream));
                });
                s.sync();
                auto& a=*lead.host;
                require(a.count==count&&std::equal(picked,picked+count,a.emitted_ids),"sampled commit mismatch");
            }
            if(!rounds&&!path.empty()&&!serial&&!env("GLIMMER_PP_NO_KV",0)){
                for(auto& r:s.ranks){
                    r->use();
                    std::ofstream f(path+"."+std::to_string(r->id)+".kv",std::ios::binary);
                    s.dump(f,r->lanes[lane].cache,5);
                    f.close();require(f.good(),"draft KV output");
                }
            }
            if(!rounds&&trace.is_open()){
                s.dump(trace,lead.cache,5);
                s.dump(trace,lead.buf,1);
                trace.close();
            }
            if(!s.ranks[0]->trace.empty())s.ranks[0]->stages();
            auto& a=*lead.host;
            for(auto& r:s.ranks){
                auto& b=*r->lanes[lane].host;
                require(a.count>0&&a.count<=16&&a.count==b.count&&a.pos==b.pos&&
                       std::equal(a.emitted_ids,a.emitted_ids+a.count,b.emitted_ids),"TP result mismatch");
            }
            if(sampling&&!spec)a.emitted_ids[0]=select(0,a.emitted_ids[0]);
            ids.insert(ids.end(),a.emitted_ids,a.emitted_ids+a.count);
            ++rounds;
            if(!sampling&&a.stop_flag)ended=true;
            emit(a.emitted_ids,a.count);
        }
        void finish(){
            double end=now();
            each([&](Rank& r){r.validate(p+ids.size()-1);});s.mesh.verify();
            if(directed){
                require(int(ids.size())==test.tokens&&std::equal(ids.begin(),ids.end(),test.ids.begin()+p),
                        "wrong teacher continuation");
                cout<<"acceptance-only "<<test.path<<" steps="<<rounds<<" n="<<ids.size()
                    <<" tau="<<double(ids.size()-1)/rounds<<std::endl;
                phase=finished;
                return;
            }
            report(end);
        }
        int restored=0;
        void report(double end=now()){
            double sec=end-started;
            int made=std::max(0,int(ids.size())-1);
            size_t page=s.ranks[0]->page_bytes();
            std::ostringstream line;
            line<<"{"<<tag()<<"\"tp\":\""<<test.topology<<"\",\"mode\":\""<<test.mode<<"\",\"precision\":\""<<test.precision
                <<"\",\"wire\":\""<<test.wire<<"\",\"prompt\":\""<<std::filesystem::path(test.path).filename().string()
                <<"\",\"n\":"<<p<<",\"cached_tokens\":"<<cached<<",\"restored_tokens\":"<<restored
                <<",\"parked\":"<<s.parked.count()<<",\"parked_mib\":"<<(s.parked.bytes(page)>>20)
                <<",\"draft_tp\":"<<s.ranks[0]->dp<<",\"prefill\":"<<batch<<",\"pp_s\":"<<(started-begin)<<",\"setup_s\":"<<(begin-origin)
                <<",\"wall_s\":"<<(end-origin)<<",\"seconds\":"<<sec
                <<",\"tok_s\":"<<(sec>0?made/sec:0)<<",\"rounds\":"<<rounds<<",\"joint_rounds\":"<<joint
                <<",\"tau\":"<<double(made)/std::max(rounds,1)<<",\"ms\":"<<sec*1000/std::max(rounds,1)<<",\"ids\":[";
            for(size_t i=0;i<ids.size();++i)line<<(i?",":"")<<ids[i];
            line<<"]}";
            phase=finished;
            s.say(line.str());
        }
        int joint=0;    // rounds shared with the other lane
    };
    void run(const Case& test){
        if(getenv("GLIMMER_TEACHER"))return force(test);
        Turn turn(*this,0,test);
        turn.open();
        while(turn.phase==Turn::prompting)turn.prompt();
        while(turn.more())turn.round();
        turn.finish();
    }
    // One drafted round for both lanes, from one read of the target's weights.
    std::unique_ptr<Graph> shared;
    const Turn* shared_by[2]{};
    int shared_live[2]{};
    void round_joint(Turn& a,Turn& b){
        Turn* both[]={&a,&b};
        bool stale=!shared;
        for(int i=0;i<2;i++){
            both[i]->grow();
            stale|=shared_by[i]!=both[i]||shared_live[i]!=both[i]->live;
        }
        auto& r=*ranks[0];
        if(stale){
            for(int i=0;i<2;i++){
                both[i]->reach();
                shared_by[i]=both[i];shared_live[i]=both[i]->live;
            }
            r.capture(shared,[&]{r.round_joint(r.lanes[a.lane],r.lanes[b.lane]);});
        }
        CU(shared->replay(r.stream));
        sync();
        for(auto t:both){t->joint++;t->complete();}
    }
    // Requests from stdin on up to `lanes` conversations at a time.
    void serve(int devices,int capacity){
        struct Request {Case test;std::unique_ptr<Options> options;uint64_t id;bool tagged;};
        std::mutex lock;
        std::condition_variable wake;
        std::deque<Request> queue;
        std::map<uint64_t,bool> replies;    // id -> go on
        bool closed=false;
        std::thread input([&]{
            string line;
            while(read_stdio_line(std::cin,line)&&line!="QUIT"){
                if(line.compare(0,4,"next")==0||line.compare(0,4,"stop")==0){
                    uint64_t id=std::strtoull(line.c_str()+4,nullptr,10);
                    std::lock_guard<std::mutex> hold(lock);
                    auto known=replies.emplace(id,true).first;
                    if(line[0]=='s')known->second=false;
                    wake.notify_one();
                    continue;
                }
                Request q{{std::to_string(devices),"graph",devices==1?"a8":"mix",devices==1?"fp32":"bf16","stdio",0},
                          std::make_unique<Options>(),0,false};
                q.tagged=request_id(line,q.id);
                string tag=q.tagged?"\"id\":"+std::to_string(q.id)+",":"";
                auto& o=*q.options;
                if(!parse_request(line,capacity,V,q.test.ids,q.test.tokens,&o)){
                    say("{"+tag+"\"error\":\"invalid ids, output budget, capacity or sampling options\"}");
                    continue;
                }
                if(o.image_rows){
                    // Acknowledge only validated requests before reading binary
                    // data so rejected requests cannot desynchronize the pipe.
                    o.image.resize(size_t(o.image_rows)*H);
                    size_t bytes=o.image.size()*2;
                    say("{"+tag+"\"image_bytes\":"+std::to_string(bytes)+"}");
                    if(!std::cin.read(reinterpret_cast<char*>(o.image.data()),bytes))break;
                }
                // GLIMMER_SAMPLED_SPEC=1 keeps sampled requests on the drafted graph.
                // It reproduces the serial path exactly; verified on one GPU only.
                if(o.temperature>0&&!(devices==1&&env("GLIMMER_SAMPLED_SPEC",0)))q.test.mode="serial";
                std::lock_guard<std::mutex> hold(lock);
                queue.push_back(std::move(q));
                wake.notify_one();
            }
            std::lock_guard<std::mutex> hold(lock);
            closed=true;
            wake.notify_one();
        });
        try{
            schedule(lock,wake,queue,replies,closed);
        }catch(const std::exception& e){
            // The input thread may be blocked in a read: leave without it.
            cerr<<"FAIL "<<e.what()<<std::endl;
            std::_Exit(1);
        }
        input.join();
    }
    template<class Queue> void schedule(std::mutex& lock,std::condition_variable& wake,Queue& queue,
                                        std::map<uint64_t,bool>& replies,bool& closed){
        vector<std::unique_ptr<Turn>> turns(ranks[0]->lanes.size());
        // Hold `lock`. Take the replies that have arrived.
        auto listen=[&]{
            for(auto& t:turns)if(t){
                auto it=replies.find(t->id);
                if(it!=replies.end()){
                    if(!it->second)t->stopped=true;
                    t->waiting=false;
                    replies.erase(it);
                }
                if(closed){t->stopped=true;t->waiting=false;}
            }
        };
        auto waits=[&]{return std::any_of(turns.begin(),turns.end(),[](auto& t){return t&&t->waiting;});};
        double spent[2]{};      // on prompts and on decoding while both want the GPU
        size_t previous=0;
        while(true){
            vector<Turn*> fresh;
            {
                std::unique_lock<std::mutex> hold(lock);
                wake.wait(hold,[&]{
                    listen();
                    bool idle=true,room=false;
                    for(auto& t:turns){
                        if(!t)room=true;
                        else if(!t->waiting)return true;
                        else idle=false;
                    }
                    return (room&&!queue.empty())||(closed&&idle);
                });
                while(!closed&&!queue.empty()){
                    vector<bool> free;
                    for(auto& t:turns)free.push_back(!t);
                    auto& q=queue.front();
                    int lane=parked.pick(q.test.ids,q.options->image,free);
                    if(lane<0)break;
                    turns[lane]=std::make_unique<Turn>(*this,lane,std::move(q.test),std::move(q.options));
                    turns[lane]->id=q.id;turns[lane]->tagged=q.tagged;
                    fresh.push_back(turns[lane].get());
                    queue.pop_front();
                }
                if(closed&&std::none_of(turns.begin(),turns.end(),[](auto& t){return bool(t);}))return;
            }
            for(auto t:fresh)t->open();
            bool prompts=false,decodes=false;
            for(auto& t:turns)if(t){
                if(t->phase==Turn::decoding&&!t->waiting&&!t->more())t->finish();
                if(t->phase==Turn::finished){
                    std::lock_guard<std::mutex> hold(lock);
                    replies.erase(t->id);
                    for(int i=0;i<2;i++)if(shared_by[i]==t.get())shared.reset();
                    t.reset();
                }else(t->phase==Turn::prompting?prompts:decodes)=true;
            }
            if(!prompts&&!decodes)continue;
            if(!prompts||!decodes)spent[0]=spent[1]=0;
            double begin=now();
            if(decodes&&(!prompts||spent[1]<=spent[0])){
                // A client answers within a fraction of a millisecond. Give it a
                // moment, so that rounds stay shared, but never stall on one.
                if(waits()){
                    std::unique_lock<std::mutex> hold(lock);
                    wake.wait_for(hold,std::chrono::milliseconds(5),[&]{listen();return !waits();});
                }
                vector<Turn*> ready;
                bool done=false;
                for(auto& t:turns)if(t&&t->phase==Turn::decoding&&!t->waiting){
                    if(t->more())ready.push_back(t.get());
                    else done=true;
                }
                if(done)continue;
                if(ready.size()==2&&ready[0]->shares()&&ready[1]->shares())round_joint(*ready[0],*ready[1]);
                else for(auto t:ready)t->round();
                if(!ready.empty()||!prompts){spent[1]+=now()-begin;continue;}
            }
            // Prompts take turns block by block.
            for(size_t k=1;k<=turns.size();k++){
                size_t i=(previous+k)%turns.size();
                if(turns[i]&&turns[i]->phase==Turn::prompting){turns[i]->prompt();previous=i;break;}
            }
            spent[0]+=now()-begin;
        }
    }
};
}
int main(int argc,char** argv){
    try{
        auto setting=[](const char* name,const char* fallback){
            return string(getenv(name)?getenv(name):fallback);
        };
        string path=setting("GLIMMER_CVEC",""),scale=setting("GLIMMER_CVEC_SCALE","1.0");
        string layers=setting("GLIMMER_CVEC_LAYERS","1:51");
        bool serve=false;
        int devices=1,capacity=12288,slots=1;
        int pos=1;
        for(int i=1;i<argc;i++){
            string key=argv[i];
            if(key=="--serve-stdio")serve=true;
            else if(key=="--gpus"||key=="--capacity"||key=="--max-context"||key=="--slots"){
                require(++i<argc,"missing "+key+" value");
                size_t used=0;
                int value=std::stoi(argv[i],&used);
                require(used==strlen(argv[i]),"invalid "+key);
                (key=="--gpus"?devices:key=="--slots"?slots:capacity)=value;
            }else if(key=="--cvec"||key=="--cvec-scale"||key=="--cvec-layers"){
                require(++i<argc && *argv[i],"missing "+key+" value");
                (key=="--cvec"?path:key=="--cvec-scale"?scale:layers)=argv[i];
            }else argv[pos++]=argv[i];
        }
        argc=pos;
        control.load(path,scale,layers);
        if(serve?argc!=2:(argc!=3&&argc!=8)){
            cerr<<"glimmer_runner MODEL_ROOT PLAN.txt | MODEL_ROOT 1|2|4|hybrid serial|graph|eager a8|mix|qad|a16 fp32|bf16 TOKENS IDS.json\n"
                <<"glimmer_runner MODEL_ROOT --serve-stdio [--gpus 1|2|4] [--capacity N] [--slots 1|2]\n"
                <<"Options: [--cvec FILE.gguf] [--cvec-scale S] [--cvec-layers FIRST:LAST]\n";
            return 2;
        }
        vector<Case> tests;int cap=32;
        if(serve){
            require(devices==1||devices==2||devices==4,"invalid device count");
            require(capacity>=32&&capacity<=1048576,"capacity must be in [32,1048576]");
            require(slots==1||(slots==2&&devices==1),"two slots need one device");
            require(!getenv("GLIMMER_TEACHER")&&!getenv("GLIMMER_AUDIT")&&!getenv("GLIMMER_PP_SAVE")
                    &&!env("GLIMMER_REPLAY_ACCEPTANCE",0),"disable diagnostics for stdio");
#ifdef _WIN32
            // The pipe also carries BF16 bytes, which must bypass CRLF and Ctrl-Z translation.
            require(_setmode(_fileno(stdin),_O_BINARY)!=-1,"cannot set stdin to binary mode");
            if(devices>1&&!getenv("GLIMMER_DRAFT_TP"))_putenv_s("GLIMMER_DRAFT_TP","2");
#else
            if(devices>1)setenv("GLIMMER_DRAFT_TP","2",0);
#endif
        }else if(argc==3){
            std::ifstream f(argv[2]);string line;
            while(std::getline(f,line)){
                if(line.empty()||line[0]=='#')continue;
                Case row;std::istringstream ss(line);
                require(bool(ss>>row.topology>>row.mode>>row.precision>>row.wire>>row.tokens>>row.path),"bad plan row");
                // Optional per-case width, method and tile for same-session A/B sweeps.
                if(ss>>row.width)ss>>row.pp_method>>row.pp_tile;
                tests.push_back(row);
            }
        }else tests.push_back({argv[2],argv[3],argv[4],argv[5],argv[7],std::stoi(argv[6])});
        require(serve||!tests.empty(),"no tests");
        for(auto& t:tests){t.load();cap=std::max(cap,int(t.ids.size())+t.tokens+16);}
        double started=now();
        Weights wt(string(argv[1])+"/packed-int4",false),dr(string(argv[1])+"/packed-int4-assistant",true);
        cerr<<"verified weights in "<<now()-started<<" s\n";
        if(serve){
            Session session(devices,false,wt,dr,capacity,slots);
            session.say("{\"ready\":true,\"capacity\":"+std::to_string(capacity)+",\"slots\":"+std::to_string(slots)+"}");
            session.serve(devices,capacity);
            return 0;
        }
        string prev;std::unique_ptr<Session> active;
        for(auto& t:tests){
            if(prev!=t.topology){
                active.reset();double load=now();
                bool hybrid=t.topology=="hybrid";
                active=std::make_unique<Session>(hybrid?4:std::stoi(t.topology),hybrid,wt,dr,cap);
                cerr<<"load "<<now()-load<<" s\n";prev=t.topology;
            }
            if(int kind=env("GLIMMER_PP_BENCH",0)){(kind==2?bench_rows:bench_wide)(*active->ranks[0]);return 0;}
            active->run(t);
        }
        return 0;
    }catch(const std::exception& e){cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
