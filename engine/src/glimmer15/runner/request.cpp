#include "request.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <istream>
#include <numeric>
#include <omp.h>

namespace glimmer {
bool read_stdio_line(std::istream& in,std::string& line) {
    if(!std::getline(in,line))return false;
    if(!line.empty()&&line.back()=='\r')line.pop_back();
    return true;
}

bool request_id(const std::string& line,uint64_t& id) {
    size_t at=line.find_first_not_of(" ",1);
    if(line.empty()||line[0]!='{'||at==std::string::npos||line.compare(at,5,"\"id\":"))return false;
    at=line.find_first_not_of(" ",at+5);
    if(at==std::string::npos||line[at]<'0'||line[at]>'9')return false;
    id=std::strtoull(line.c_str()+at,nullptr,10);
    return true;
}

bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens,Options* options) {
    using json=nlohmann::json;
    if(line.size()>size_t(capacity)*16+256) return false;
    auto j=json::parse(line,nullptr,false);
    if(!j.is_object() || (!options && j.size()!=2) || !j.contains("ids") || !j.contains("max_tokens"))
        return false;
    if(options){
        *options=Options{};
        auto& o=*options;
        for(auto& [key,v]:j.items()){
            if(key=="ids" || key=="max_tokens" || (key=="id" && v.is_number_unsigned()))continue;
            if(key=="stream" && v.is_boolean())o.stream=v;
            else if(key=="feedback" && v.is_boolean())o.feedback=v;
            else if(key=="reuse" && v.is_boolean())o.reuse=v;
            else if(key=="image_rows" && v.is_number_unsigned() && v.get<uint64_t>()<=65536)o.image_rows=v;
            else if(key=="temperature" && v.is_number() && v>=0 && v<=2)o.temperature=v;
            else if(key=="top_p" && v.is_number() && v>0 && v<=1)o.top_p=v;
            else if(key=="min_p" && v.is_number() && v>=0 && v<=1)o.min_p=v;
            else if(key=="top_k" && v.is_number_unsigned() && v.get<uint64_t>()<=uint64_t(vocab))o.top_k=v;
            else if(key=="seed" && v.is_number_integer())o.rng.seed(v.get<uint64_t>());
            else return false;
        }
        if(o.feedback && !o.stream)return false;
        if(o.temperature>0 && !j.contains("seed"))o.rng.seed(std::random_device{}());
    }
    auto& input=j.at("ids");
    auto& limit=j.at("max_tokens");
    if(!input.is_array() || input.empty() || !limit.is_number_unsigned() ||
       limit.get<uint64_t>()<1 || limit.get<uint64_t>()>16384) return false;
    tokens=limit.get<int>();
    if(input.size()+tokens+16>size_t(capacity)) return false;
    ids.clear();
    for(auto& id:input){
        if(!id.is_number_unsigned() || id.get<uint64_t>()>=uint64_t(vocab)) return false;
        ids.push_back(id.get<int>());
    }
    if(options && options->image_rows){
        // Negative IDs never arrive from the wire. They index normalized BF16
        // rows for prefill only, and cannot match a text-only cache entry.
        int rows=0;
        for(auto& id:ids)if(id==200092)id=-(++rows);
        if(rows!=options->image_rows)return false;
    }
    return true;
}

// Input scores have already been rounded and soft-capped by the target.
// Each call reuses the option's buffers; every result is bit-identical to
// a plain sequential loop over IDs ordered by (score desc, ID asc).
int Options::sample(const std::vector<float>& logits){
    auto& ids=order;
    ids.resize(logits.size());
    std::iota(ids.begin(),ids.end(),0);
    auto better=[&](int a,int b){
        return logits[a]==logits[b]?a<b:logits[a]>logits[b];
    };
    if(top_k && size_t(top_k)<ids.size()){
        std::nth_element(ids.begin(),ids.begin()+top_k,ids.end(),better);
        ids.resize(top_k);
    }
    // The best score's value; ties and the sign of zero cannot change it here.
    float best=-INFINITY;
    for(int i:ids)best=std::max(best,logits[i]);
    double peak=best;
    if(min_p>0){
        double cutoff=peak+temperature*std::log(min_p);
        ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int i){return logits[i]<cutoff;}),ids.end());
    }
    if(top_p<1){
        // Same strict order as better(): score descending (with -0 == +0), then ID.
        keys.resize(ids.size());
        for(size_t k=0;k<ids.size();k++){
            float v=logits[ids[k]];
            uint32_t b;std::memcpy(&b,&v,4);
            if(v==0)b=0;
            b=b&0x80000000u?~b:b|0x80000000u;
            keys[k]=uint64_t(~b)<<32|uint32_t(ids[k]);
        }
        // Keys are unique, so this LSD radix sort gives std::sort's order.
        spare.resize(keys.size());
        std::vector<uint32_t> count(65537);
        for(int shift=0;shift<64;shift+=16){
            std::fill(count.begin(),count.end(),0);
            for(auto key:keys)count[((key>>shift)&65535)+1]++;
            if(*std::max_element(count.begin(),count.end())==keys.size())continue;
            for(int i=0;i<65536;i++)count[i+1]+=count[i];
            for(auto key:keys)spare[count[(key>>shift)&65535]++]=key;
            keys.swap(spare);
        }
        for(size_t k=0;k<ids.size();k++)ids[k]=int(uint32_t(keys[k]));
    }
    // Terms in parallel with scalar exp, then one ordered sum: the same
    // doubles as a sequential loop, whatever the thread count.
    int n=int(ids.size());
    cdf.resize(n);
    #pragma omp parallel if(n>=16384)
    {
        int t=omp_get_thread_num(),k=omp_get_num_threads();
        int lo=int(int64_t(n)*t/k),hi=int(int64_t(n)*(t+1)/k);
#ifdef _MSC_VER
        #pragma loop(no_vector)
#endif
        for(int i=lo;i<hi;i++)cdf[i]=std::exp((logits[ids[i]]-peak)/temperature);
    }
    double total=0;
    for(double& c:cdf)c=total+=c;
    auto end=std::lower_bound(cdf.begin(),cdf.end(),total*top_p);
    double draw=std::uniform_real_distribution<double>(0,*end)(rng);
    return ids[std::upper_bound(cdf.begin(),end,draw)-cdf.begin()];
}
}
