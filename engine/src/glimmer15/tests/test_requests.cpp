#include "runner/request.hpp"
#include "runner/control.hpp"
#include "runner/conversations.hpp"
#include <numeric>
#include <iostream>
#include <sstream>
#include <stdexcept>

int main() try {
    std::vector<int> ids;
    int tokens=0;
    auto parse=[&](const char* s){return glimmer::parse_request(s,32,202048,ids,tokens);};
    if(!parse(R"({"ids":[0,202047],"max_tokens":14})") ||
       tokens!=14 || ids!=std::vector<int>{0,202047})
        throw std::runtime_error("valid request");
    for(auto s:{"", "[]", "null", R"({"ids":[0]})",
                R"({"ids":[0,1],"max_tokens":15})", R"({"ids":[],"max_tokens":1})",
                R"({"ids":[202048],"max_tokens":1})", R"({"ids":[-1],"max_tokens":1})",
                R"({"ids":[0],"max_tokens":0})", R"({"ids":[0],"max_tokens":1.25})",
                R"({"ids":[0],"max_tokens":18446744073709551615})"})
        if(parse(s)) throw std::runtime_error("invalid request accepted");
    if(!parse(R"({"ids":[0],"max_tokens":1})") || tokens!=1 || ids.size()!=1)
        throw std::runtime_error("state after invalid input");

    glimmer::Options options;
    if(!glimmer::parse_request(R"({"ids":[3,200092,200092],"image_rows":2,"max_tokens":1})",
                               32,202048,ids,tokens,&options) || ids!=std::vector<int>{3,-1,-2})
        throw std::runtime_error("image row indexing");
    for(auto rows:{"2","0.5","-1","65537"})
        if(glimmer::parse_request(std::string(R"({"ids":[200092],"max_tokens":1,"image_rows":)")+rows+"}",
                                  32,202048,ids,tokens,&options))
            throw std::runtime_error("invalid image rows accepted");
    // Text framing must not consume CRLF or Ctrl-Z inside the binary payload.
    std::istringstream wire("request\r\n\r\n\x1a" "next\r\nQUIT\n");
    std::string line;
    char payload[3];
    if(!glimmer::read_stdio_line(wire,line) || line!="request" ||
       !wire.read(payload,sizeof(payload)) || std::string(payload,sizeof(payload))!="\r\n\x1a" ||
       !glimmer::read_stdio_line(wire,line) || line!="next" ||
       !glimmer::read_stdio_line(wire,line) || line!="QUIT")
        throw std::runtime_error("mixed text and binary framing");
    auto opts=[&](std::string fields){
        return glimmer::parse_request(R"({"ids":[1],"max_tokens":1,)"+fields+"}",32,4,ids,tokens,&options);
    };
    for(auto s:{R"("stream":1)", R"("feedback":true)", R"("temperature":-1)",
                R"("top_k":5)", R"("top_k":-1)", R"("seed":2.5)", R"("min_p":1.1)",
                R"("reuse":0)", R"("top_p":0)", R"("unknown":false)"}){
        if(opts(s))throw std::runtime_error("invalid option accepted");
    }
    uint64_t id=0;
    if(!glimmer::request_id(R"({"id": 42, "ids":[1]})",id)||id!=42||!glimmer::request_id(R"({"id":7,"ids":[]})",id)||id!=7||
       glimmer::request_id(R"({"ids":[1]})",id)||glimmer::request_id(R"({"id":"7"})",id)||glimmer::request_id("",id)||
       !opts(R"("id":9)")||opts(R"("id":-9)"))
        throw std::runtime_error("request id");
    if(!opts(R"("stream":true,"feedback":true,"reuse":false,"temperature":1,"seed":-1,"top_k":1)")
       || !options.feedback || options.reuse || options.sample({1,2,5,4})!=2)
        throw std::runtime_error("stream or top-k");
    for(auto s:{R"("temperature":1,"min_p":0.9)",R"("temperature":1,"top_p":0.1)"}) {
        if(!opts(s)||options.top_k||options.stream||!options.reuse)
            throw std::runtime_error("options reset");
        for(int i=0;i<32;i++)
            if(options.sample({1,2,5,4})!=2)throw std::runtime_error("sample filter");
    }

    glimmer::Control v;
    v.load("","0.25","51:51");
    if(v.first!=51 || v.last!=51 || v.scale!=0.25f || !v.directions.empty())
        throw std::runtime_error("control settings");
    for(auto range:{"0:1","51:52","2:1","1","1:1:1","1:"}){
        try { v.load("","1",range); }
        catch(const std::runtime_error&) { continue; }
        throw std::runtime_error("invalid layer range accepted");
    }
    {
        // Conversations: longest prefix, forks, short prompts, images, eviction.
        using C=glimmer::Conversations;
        constexpr size_t page=100;
        auto check=[](bool ok,const char* why){if(!ok)throw std::runtime_error(why);};
        auto prompt=[](int n,int from){std::vector<int> v(n);std::iota(v.begin(),v.end(),from);return v;};
        auto pages=[](int n){
            C::Pages p(1);
            for(int i=0;i<(n+C::page_rows-1)/C::page_rows;i++)p[0].emplace_back(new char[page]);
            return p;
        };
        std::vector<uint16_t> none;
        C store(10*page);
        auto a=prompt(5000,0),b=prompt(5000,100000);
        store.close(0,a,none,pages(5000));
        store.close(0,b,none,pages(5000));
        // Back to A: nothing of it is left on the card.
        auto longer=a;longer.push_back(7);
        auto m=store.open(0,longer,none,true);
        check(m.cached==5000&&m.on_card==0&&m.pages[0].size()==3&&store.count()==1,"switch back");
        check(m.pages[0][0].use_count()==1,"continued prompt still shared");
        store.close(0,longer,none,std::move(m.pages));
        // The same prompt again: one row runs, all others are on the card.
        m=store.open(0,longer,none,true);
        check(m.cached==5000&&m.on_card==5000,"repeat");
        store.close(0,longer,none,std::move(m.pages));
        // A long remainder survives a fork and shares the prefix pages.
        auto fork=prompt(3000,0);fork.push_back(5);
        m=store.open(0,fork,none,true);
        check(m.cached==3000&&m.on_card==3000&&m.pages[0].size()==2&&m.pages[0][0].use_count()==2,"fork");
        store.close(0,fork,none,std::move(m.pages));
        check(store.count()==3&&store.bytes(page)==6*page,"shared pages counted once");
        check(store.open(0,longer,none,true).on_card==3000,"card holds only the common prefix");
        store.close(0,prompt(10,9),none,pages(10));
        size_t before=store.count();
        check(store.open(0,b,none,false).cached==0,"reuse off");
        check(store.count()==before-1,"short prompt kept");
        // Same patch IDs, other pixels.
        C images(10*page);
        std::vector<int> picture{1,-1,2,3};
        std::vector<uint16_t> red(C::row,1),blue(C::row,2);
        images.close(0,picture,red,pages(4));
        check(images.open(0,{1,-1,2,3,4},blue,true).cached==1,"other image matched");
        images.close(0,picture,red,pages(4));
        check(images.open(0,{1,-1,2,3,4},red,true).cached==4,"same image missed");
        // Least recently used first; the running prompt's pages always count.
        C small(4*page);
        small.close(0,a,none,pages(3000));
        small.close(0,b,none,pages(3000));
        small.trim(pages(3000),0,page);
        check(small.count()==1&&small.open(0,a,none,true).cached==0,"eviction order");
        small.trim(pages(20000),0,page);
        check(small.count()==0&&!small.drop_oldest(),"running prompt above the limit");
        // Two lanes: each remembers its own card rows; both see all prompts.
        C two(20*page,2);
        two.close(0,a,none,pages(5000));
        check(two.pick(b,none,{true,true})==1,"unused lane first");
        two.close(1,b,none,pages(5000));
        check(two.pick(longer,none,{true,true})==0&&two.pick(longer,none,{false,true})==1,"lane with the prefix");
        m=two.open(1,longer,none,true);
        check(m.cached==5000&&m.on_card==0,"prompt from the other lane");
        two.close(1,longer,none,std::move(m.pages));
        check(two.pick(prompt(50,70000),none,{true,true})==0,"longest unused lane");
        // Lost pages: the card's rows alone cannot restore the rings.
        small.close(0,a,none,{});
        check(small.open(0,longer,none,true).cached==0,"unsaved prompt reused");
    }
    std::cout<<"request tests passed\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
