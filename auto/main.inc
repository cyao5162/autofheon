#include "batch_main.h"
void extendRes(HEController& he, HEContext c, const fs::path& keydir,const fs::path& out) {
        for(string file:{"layer2.bin","layer3.bin","fc_layer.bin"}) {
            loadLayerKeys(c,keydir,file);
            vector<int> missing;
            const auto& map=c->GetEvalAutomorphismKeyMap(he.getPublicKey()->GetKeyTag());
            vector<int> requested=file=="layer2.bin"?vector<int>{-8192}:vector<int>{-8192,8192,4096,-4096};
            if(file=="fc_layer.bin")requested={-1,1,2,4,8,16,32,64,128,256,512,1024,2048};
            for(int r:requested)if(!map.count(FindAutomorphismIndex2nComplex(r,c->GetCyclotomicOrder())))missing.push_back(r);
            cout<<file<<" added_rotation_steps";for(int r:missing)cout<<' '<<r;cout<<endl;
            if(!missing.empty())he.add_and_persist_rotation_keys(missing,file);
        }
        describeKeys(he,c,keydir,out/"key_memory.csv");
}
int main(int argc,char** argv) {
    return batchMain<Runner>(argc, argv, 3, extendRes, [](Runner& r,int bits){
        r.earlyStride=(bits&1)?8192:0;
        r.lateStride=(bits&2)?4096:0;
        return SlotLayout{(r.earlyStride?2:1)*(r.lateStride?2:1),r.lateStride?4096:r.earlyStride?8192:slots};
    }, [](Runner& r,const vector<Ctext>& in){return r.forward(in);}, "resnet20");
}
