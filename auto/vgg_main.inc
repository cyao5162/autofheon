vector<int> extraSteps(int p) {
    vector<int> steps;
    for(int r=512;r<=8192;r*=2){steps.push_back(r);steps.push_back(-r);}
    if(p>=5){
        for(int i=1;i<=32;++i)steps.push_back(-i);
        for(int i=1;i<=1024;i*=2)steps.push_back(i);
    }
    return steps;
}
void extendVgg(HEController& he,HEContext cc,const fs::path& dir,const fs::path& output) {
    ofstream out(output/"key_memory.csv");
    out<<"stage,total_indices,bootstrap_indices,bootstrap_payload_B,total_payload_B,serialized_B,resident_KiB\n";
    auto ids=cc->GetScheme()->EvalBootstrapKeyMapIndices(cc,slots);set<uint32_t> bs(ids.begin(),ids.end());
    for(int p=1;p<=6;++p){
        auto file=p==6?string("fc_layer.bin"):"layer"+to_string(p)+".bin";
        loadLayerKeys(cc,dir,file);
        auto tag=he.getPublicKey()->GetKeyTag();set<int> missing;
        {const auto& map=cc->GetEvalAutomorphismKeyMap(tag);
         for(int r:extraSteps(p))
            if(!map.count(FindAutomorphismIndex2nComplex(r,cc->GetCyclotomicOrder())))missing.insert(r);}
        if(!missing.empty())he.add_and_persist_rotation_keys(vector<int>(missing.begin(),missing.end()),file);
        const auto& map=cc->GetEvalAutomorphismKeyMap(tag);
        uint64_t all=0,bootBytes=0;int boots=0;
        for(const auto& [idx,key]:map){
            uint64_t bytes=0;
            for(auto& part:key->GetAVector())bytes+=rnsBytes(part);
            for(auto& part:key->GetBVector())bytes+=rnsBytes(part);
            all+=bytes;
            if(bs.count(idx)){bootBytes+=bytes;++boots;}
        }
        out<<file<<','<<map.size()<<','<<boots<<','<<bootBytes<<','<<all<<','<<fs::file_size(dir/("rotation_keys_"+file))<<','<<rssKiB()<<endl;
    }
}
#include "batch_main.h"
int main(int argc,char** argv) {
    return batchMain<VggRunner>(argc, argv, 15, extendVgg, [](VggRunner& r,int bits){
        for(int i=0;i<4;++i)r.cut[i]=bits&(1<<i);
        return r.layoutAt(4);
    }, [](VggRunner& r,const vector<Ctext>& in){return r.run(in);}, "vgg11");
}
