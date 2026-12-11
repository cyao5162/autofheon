#include "resnet_runner.h"
#include <array>
struct VggRunner : Runner {
    using Runner::Runner;
    array<bool,4> cut{};
    vector<Ctext> inputs;
    static constexpr array<int,5> width={32,16,8,4,2};
    static constexpr array<int,5> channels={16,32,64,128,128};
    static constexpr array<int,4> packedStride={8192,4096,2048,512};
    static constexpr array<int,4> poolFeatures={4096,2048,1024,512};

    int countAt(int phase) const {
        int k=1;
        for(int p=0;p<phase;++p)if(cut[p])k*=2;
        return k;
    }
    SlotLayout layoutAt(int phase) const {
        int d=slots;
        for(int p=0;p<phase;++p)if(cut[p])d=max(packedStride[p],1024);
        return {countAt(phase),d};
    }
    Ctext laneRotate(Ctext x,int offset) {
        if(offset%512)throw logic_error("unaligned lane shuffle");
        int step=offset%slots;
        if(step>slots/2)step-=slots;
        if(step<-slots/2)step+=slots;
        int sign=step<0?-1:1;
        for(int bit=512;bit<=slots/2;bit*=2)
            if(abs(step)&bit)x=rotate(x,bit*sign);
        return x;
    }
    Ctext combine(Ctext a,Ctext b,SlotLayout old,SlotLayout target,int valid) {
        return compactMerge({a,b},old,target.stride,valid,[&](Ctext x,int n){return laneRotate(x,n);});
    }
    Ctext pool(Ctext x,int phase,int w,int ch) {
        auto t=Clock::now();int n=w*w*ch;
        auto row=rotate(x,w);
        vector<Ctext> window{x,rotate(x,1),row,rotate(row,1)};x=cc->EvalAddMany(window);
        auto scale=mask("pool_avg_"+to_string(w),x->GetLevel(),n,[](int){return .25;});
        x=cc->EvalMult(x,scale);
        event("pool_sum","pool"+to_string(phase+1),t,n/4);
        return down(x,w,ch,"pool"+to_string(phase+1));
    }
    Ctext evalPhase(int p,size_t firstImage) {
        auto key="layer"+to_string(p+1)+".bin";
        auto layout=layoutAt(p);
        Ctext x;
        if(!p)x=inputs.at(firstImage);
        else {
            x=evalPhase(p-1,firstImage);
            if(cut[p-1]) {
                auto previous=layoutAt(p-1);
                auto y=dry?x:evalPhase(p-1,firstImage+previous.count);
                stage="after_pool"+to_string(p);
                x=combine(x,y,previous,layout,poolFeatures[p-1]);
            }
        }
        auto phase="stage"+to_string(p+1);
        return segment(phase,layout,[&]{
            lanes=layout;stage=phase;keys(key);
            int cin=p?channels[p-1]:3;
            const int first[]={1,2,3,5,7};
            for(int j=0;j<(p<2?1:2);++j){
                string name="conv"+to_string(first[p]+j);
                if(p>=2)x=boot(x,name+"_in");
                x=conv(x,name,width[p],cin,channels[p]).first;
                if(p>=2)x=boot(x,name+"_out");
                x=relu(x,relu_scales::vgg11_scale(name),channels[p]*width[p]*width[p],name);
                cin=channels[p];
            }
            if(p>0)x=boot(x,"before_pool"+to_string(p+1));
            if(p<4)x=pool(x,p,width[p],channels[p]);
            return x;
        });
    }
    Ctext placeGroups(vector<Ctext>& groups) {
        auto y=groups.back();
        for(int i=static_cast<int>(groups.size())-2;i>=0;--i)
            y=cc->EvalAdd(rotate(y,-32),groups[i]);
        return y;
    }
    Ctext gap(Ctext x) {
        auto t=Clock::now();
        x=cc->EvalAdd(x,rotate(x,1));
        x=cc->EvalAdd(x,rotate(x,2));
        auto selector=mask("gap_average",x->GetLevel(),1,[](int){return .25;});
        if(dry)x=cc->EvalMult(x,selector);
        else{
            vector<Ctext> groups;
            Ctext group;
            for(int ch=0;ch<128;++ch){
                if(ch)x=rotate(x,4);
                auto value=rotate(cc->EvalMult(x,selector),-(ch%32));
                group=group?cc->EvalAdd(group,value):value;
                if(ch%32==31){groups.push_back(group);group.reset();}
            }
            x=placeGroups(groups);
        }
        event("gap","gap",t,128);return x;
    }
    void prepareDense(const string& id,const string& name,int cin,int cout,int level) {
        if(!dry||!bank.preparedLayers.insert(id).second)return;
        auto marker=bank.dir/(id+".ready");
        if(fs::exists(marker)){
            for(int j=0;j<cout;++j)bank.diskBytes+=fs::file_size(bank.dir/(id+"_"+to_string(j)+".bin"));
            return;
        }
        auto raw=load_fc_weights(weights+name+"_weight.csv",cout,cin);
        for(int j=0;j<cout;++j)bank.save(id,j,{bank.encode(lanes.repeat(raw.at(j)),level)});
        ofstream done(marker);done<<cout<<'\n';if(!done)throw runtime_error("dense cache marker");
    }
    Ctext dense(Ctext x,int cin,int cout,string name,bool activate) {
        x=boot(x,name+"_in");
        auto t=Clock::now();int level=x->GetLevel();
        string id=PlainBank::layerId(name,lanes,level);
        prepareDense(id,name,cin,cout,level);
        auto b=bias(name,1,level);
        Ctext result;
        if(dry){auto w=first(cin,level);auto v=cc->EvalMult(x,w);result=cc->EvalMult(v,first(1,v->GetLevel()));}
        else {
            vector<Ctext> groups;Ctext group;
            for(int j=0;j<cout;++j) {
                auto w=bank.read(id,j,1,level).front();
                auto v=cc->EvalSum(cc->EvalMult(x,w),cin);
                v=rotate(cc->EvalMult(v,first(1,v->GetLevel())),-(j%32));
                group=group?cc->EvalAdd(group,v):v;
                if(j%32==31||j+1==cout){groups.push_back(group);group.reset();}
            }
            result=placeGroups(groups);
        }
        result=cc->EvalAdd(result,b);event("fc",name,t,cout);
        if(activate) {
            result=boot(result,name+"_out");
            result=relu(result,relu_scales::vgg11_scale(name),cout,name);
        }
        return result;
    }
    vector<Ctext> run(const vector<Ctext>& batch) {
        inputs=batch;
        vector<Ctext> outputs;
        auto layout=layoutAt(4);
        for(size_t i=0;i<batch.size();i+=layout.count) {
            auto trunk=evalPhase(4,i);stage="stage5";
            auto head=layout;
            if(head.stride<1024)throw logic_error("packed FC output requires 1024 slots per sample");
            auto output=segment("head",head,[&]{
                lanes=head;stage="tail";keys("layer5.bin");
                auto x=gap(trunk);keys("fc_layer.bin");
                x=dense(x,128,1024,"fc1",true);x=dense(x,1024,1024,"fc2",true);
                return dense(x,1024,10,"fc3",false);
            });
            outputs.push_back(output);
            if(dry)break;
        }
        inputs.clear();return outputs;
    }
};
#ifndef CHAPTER3_KERNEL_TEST
#include "vgg_main.inc"
#endif
