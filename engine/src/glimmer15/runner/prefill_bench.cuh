// Included after Rank, used only in the opt-in one-device comparison.
// Layer 0 packed weights. Identical bounded BF16 inputs for all methods.
__global__ void sample(B* x){
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned h=(i*747796405u+2891336453u);
    h=((h>>((h>>28)+4))^h)*277803737u;
    x[i]=B((int(h%2049)-1024)/512.f);
}
void bench_wide(Rank& r){
    require(r.n==1&&r.batch==512,"prefill benchmark needs one device, M512");
    auto st=r.stream;
    auto& a=r.layers[0];
    auto& z=r.w;
    cudaEvent_t begin,end;CU(cudaEventCreate(&begin));CU(cudaEventCreate(&end));
    sample<<<512*I/256,256,0,st>>>(z.x);
    using Method=prefill::Method;
    std::vector<std::tuple<string,Method,int>> methods={
        {"blocks",Method::Blocks,64},{"64x64",Method::Exact,64},{"64x128",Method::Exact,128},{"join",Method::Exact,32}};
    if(env("GLIMMER_PP_LT",0)){
        methods.emplace_back("bf16",Method::LtBF16,128);
        methods.emplace_back("fp16",Method::LtHalf,128);
        methods.emplace_back("fp16f",Method::LtHalfFloat,128);
    }
    cout<<"m,op,method,us,tops,diff,elements,absmax,rms,nonfinite\n";
    for(int rows:{256,512})for(string name:{"q","swiglu","o","down","o16","down16"}){
        bool pair=name=="swiglu",a8=name.find("16")==string::npos;
        l::Job j;
        j.w[0]=name=="q"?a.q:pair?a.g:name[0]=='o'?a.o:a.down;
        j.m=rows;
        int k=j.w[0].l.k,n=j.w[0].l.n;
        if(a8){
            j.a={z.z.a,z.z.scale,z.z.sum};
            for(int i=0;i<rows;i+=128){
                l::A8 part{j.a.a+i*k,j.a.scale+i,j.a.sums+i*(k/256)};
                CU(l::quantize(z.x+i*k,128,k,0,part,nullptr,nullptr,st));
            }
            j.split=pair?1:4;j.compact=!pair;j.quarters=!pair&&name!="q";j.half_sums=r.halves;
        }else{
            j.x=z.x;j.split=k==I?2:8;
        }
        if(pair){j.count=2;j.swiglu=j.single_silu=true;j.w[1]=a.u;}
        j.rounded=z.g;
        std::vector<B> ref(rows*n),host(rows*n);
        for(auto& [tag,mode,tile]:methods){
            prefill::Linear op(mode,tile);
            auto run=[&]{CU(op.run(j,r.scratch,r.size,st));};
            run();run();r.sync();
            std::unique_ptr<Graph> graph;
            r.capture(graph,run);
            constexpr int it=12;
            CU(cudaEventRecord(begin,st));
            for(int i=0;i<it;i++)CU(graph->replay(st));
            CU(cudaEventRecord(end,st));r.sync();
            float ms;CU(cudaEventElapsedTime(&ms,begin,end));
            double us=ms*1000./it;
            CU(cudaMemcpy(host.data(),z.g,host.size()*2,cudaMemcpyDeviceToHost));
            if(mode==Method::Blocks)ref=host;
            int diff=0,bad=0;double worst=0,sq=0;
            for(size_t i=0;i<host.size();i++){
                double d=std::abs(double(float(ref[i]))-float(host[i]));
                if(!std::isfinite(d))bad++;
                diff+=std::memcmp(&ref[i],&host[i],2)!=0;
                worst=std::max(worst,d);sq+=d*d;
            }
            cout<<rows<<","<<name<<","<<tag<<","<<us<<","<<(2.*rows*k*n*j.count/us/1.e6)
                <<","<<diff<<","<<host.size()<<","<<worst<<","<<std::sqrt(sq/host.size())<<","<<bad<<std::endl;
        }
    }
    cudaEventDestroy(begin);cudaEventDestroy(end);
}

// Decode steps that two conversations could share: 16 rows twice against 32 rows once.
void bench_rows(Rank& r){
    require(r.n==1&&r.batch>=128,"row benchmark needs one device, M128 or wider");
    r.mode=Rank::int8;
    auto st=r.stream;
    auto& a=r.layers[0];
    auto& z=r.w;
    cudaEvent_t begin,end;CU(cudaEventCreate(&begin));CU(cudaEventCreate(&end));
    sample<<<128*I/256,256,0,st>>>(z.x);
    auto time=[&](auto run){
        run();run();r.sync();
        std::unique_ptr<Graph> graph;
        r.capture(graph,run);
        constexpr int it=200;
        CU(graph->replay(st));
        CU(cudaEventRecord(begin,st));
        for(int i=0;i<it;i++)CU(graph->replay(st));
        CU(cudaEventRecord(end,st));r.sync();
        float ms;CU(cudaEventElapsedTime(&ms,begin,end));
        return ms*1000./it;
    };
    cout<<"op,rows,us,diff,elements\n";
    for(string name:{"qkvg","o","gate_up","down"}){
        l::Job j;
        if(name=="qkvg"){j.count=4;j.w[0]=a.q;j.w[1]=a.k;j.w[2]=a.v;j.w[3]=a.gate;}
        else if(name=="gate_up"){j.count=2;j.w[0]=a.g;j.w[1]=a.u;j.swiglu=j.single_silu=true;}
        else j.w[0]=name=="o"?a.o:a.down;
        int k=j.w[0].l.k,width=0;
        for(int i=0;i<(j.swiglu?1:j.count);i++)width+=j.w[i].l.n;
        j.a={z.z.a,z.z.scale,z.z.sum};
        for(int i=0;i<128;i+=32)
            CU(l::quantize(z.x+i*k,32,k,0,{j.a.a+i*k,j.a.scale+i,j.a.sums+i*(k/256)},nullptr,nullptr,st));
        std::vector<B> ref,host;
        for(int rows:{16,32,64,128}){
            j.m=rows;j.rounded=z.g;
            auto run=[&]{auto job=j;r.run(job,st);};
            double us=time(run);
            // Reference: one 16-row pass per block.
            ref.resize(size_t(rows)*width);host.resize(ref.size());
            CU(cudaMemcpy(host.data(),z.g,host.size()*2,cudaMemcpyDeviceToHost));
            for(int i=0;i<rows;i+=16){
                auto job=j;job.m=16;
                job.a={j.a.a+i*k,j.a.scale+i,j.a.sums+i*(k/256)};
                r.run(job,st);r.sync();
                CU(cudaMemcpy(ref.data()+size_t(i)*width,z.g,size_t(16)*width*2,cudaMemcpyDeviceToHost));
            }
            size_t diff=0;
            for(size_t i=0;i<ref.size();i++)diff+=std::memcmp(&ref[i],&host[i],2)!=0;
            cout<<name<<","<<rows<<","<<us<<","<<diff<<","<<ref.size()<<std::endl;
        }
    }
    auto gain=r.cfg.layers[1];
    for(int rows:{16,32}){
        cout<<"norm,"<<rows<<","<<time([&]{t::norm(rows,z.res,z.branch,gain.post_attn,gain.pre_ffn,z.taps,z.z,false,st);})<<",,\n";
        cout<<"quant,"<<rows<<","<<time([&]{t::quantize_local(rows,I,z.x,z.z,st);})<<",,"<<std::endl;
    }
    cudaEventDestroy(begin);cudaEventDestroy(end);
}
