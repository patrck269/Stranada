#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_set>
#include <vector>

namespace glimmer {
// Prompts whose KV is complete in host memory. The latest one of each lane
// also has its global rows on the card. Pages are per rank and shared between prompts
// with a common prefix; a writer copies a shared page first.
class Conversations {
public:
    using Page=std::shared_ptr<char[]>;
    using Pages=std::vector<std::vector<Page>>;
    static constexpr int page_rows=2048,row=6656;
    // Rows whose loss costs well under a second: not worth a host page.
    static constexpr int small=1024;
    struct Match {
        int cached=0;   // rows of the new prompt that need no prefill
        int on_card=0;  // of those, rows the lane's global KV already holds
        Pages pages;    // per rank, covering `cached`
    };
    explicit Conversations(size_t limit,int lanes=1):limit(limit),cards(lanes){}

    // The free lane that needs the shortest upload, else the longest unused one.
    int pick(const std::vector<int>& ids,const std::vector<uint16_t>& image,const std::vector<bool>& free)const{
        int lane=-1,rows=0;
        for(int i=0;i<int(cards.size());i++)if(free[i]){
            int n=cards[i]?common(*cards[i],ids,image):0;
            bool older=lane>=0&&(!cards[i]||(cards[lane]&&cards[i]->used<cards[lane]->used));
            if(lane<0||n>rows||(n==rows&&older)){lane=i;rows=n;}
        }
        return lane;
    }

    Match open(int lane,const std::vector<int>& ids,const std::vector<uint16_t>& image,bool reuse){
        Match result;
        auto& card=cards[lane];
        Entry* best=nullptr;
        if(reuse)for(auto& e:entries){
            if(e->pages.empty())continue;
            int n=common(*e,ids,image);
            if(n>result.cached||(n==result.cached&&n&&e==card)){result.cached=n;best=e.get();}
        }
        if(card&&result.cached)result.on_card=std::min(result.cached,common(*card,ids,image));
        if(best){
            // The rest of the old prompt goes on living only if it is long.
            bool fork=int(best->ids.size())-result.cached>=small;
            result.pages=fork?best->pages:std::move(best->pages);
            for(auto& rank:result.pages)rank.resize((result.cached+page_rows-1)/page_rows);
            best->used=++clock;
            if(!fork)erase(best);
        }
        // A short prompt is kept only while it is its lane's latest one.
        if(card&&int(card->ids.size())<small)erase(card.get());
        return result;
    }
    // The finished prompt. Empty pages: not reusable, but it owns the card.
    void close(int lane,const std::vector<int>& ids,std::vector<uint16_t> image,Pages pages){
        auto& card=cards[lane];
        card=std::make_shared<Entry>();
        card->ids=ids;card->image=std::move(image);card->pages=std::move(pages);card->used=++clock;
        if(!card->pages.empty())entries.push_back(card);
    }
    // Drop the least recently used prompts until the pages of the running
    // prompt and `more` new bytes fit.
    void trim(const Pages& active,size_t more,size_t page_bytes){
        while(!entries.empty()&&bytes(page_bytes,active)+more>limit)drop_oldest();
    }
    bool drop_oldest(){
        if(entries.empty())return false;
        erase(std::min_element(entries.begin(),entries.end(),[](auto& a,auto& b){return a->used<b->used;})->get());
        return true;
    }
    size_t count()const{return entries.size();}
    size_t bytes(size_t page_bytes,const Pages& active={})const{
        std::unordered_set<const char*> seen;
        size_t images=0;
        for(auto& rank:active)for(auto& page:rank)seen.insert(page.get());
        for(auto& e:entries){
            images+=e->image.size()*2;
            for(auto& rank:e->pages)for(auto& page:rank)seen.insert(page.get());
        }
        return seen.size()*page_bytes+images;
    }
private:
    struct Entry {
        std::vector<int> ids;
        std::vector<uint16_t> image;
        Pages pages;
        uint64_t used=0;
    };
    size_t limit;
    uint64_t clock=0;
    std::vector<std::shared_ptr<Entry>> entries;
    std::vector<std::shared_ptr<Entry>> cards;  // per lane: whose rows its global KV holds

    // At least one row always runs, to recover the next-token scores.
    static int common(const Entry& e,const std::vector<int>& ids,const std::vector<uint16_t>& image){
        int n=0,end=int(std::min(e.ids.size(),ids.size()-1));
        while(n<end&&e.ids[n]==ids[n]){
            if(ids[n]<0){
                size_t at=size_t(-1-ids[n])*row;
                if(std::memcmp(e.image.data()+at,image.data()+at,row*2))break;
            }
            ++n;
        }
        return n;
    }
    void erase(const Entry* e){
        entries.erase(std::remove_if(entries.begin(),entries.end(),[&](auto& x){return x.get()==e;}),entries.end());
    }
};
}
