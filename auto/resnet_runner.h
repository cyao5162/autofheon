#pragma once
// Experiment derived from stamcenter/fheon ResNet20Optimized, commit 289c4df (MIT).
#include "plain_bank.h"
#include "math/chebyshev.h"
#include "fheon/inference/StandardController.h"
#include "ReluScales.h"
#include <sys/resource.h>
#include <unistd.h>
#include <malloc.h>
#include <atomic>
#include <thread>
#include <mutex>
#include <iomanip>
using namespace experiment;
using namespace fheon;
using namespace std;
using Clock=std::chrono::steady_clock;
double elapsedSeconds(Clock::time_point t) { return chrono::duration<double>(Clock::now()-t).count(); }
long rssKiB() { long total=0,res=0; ifstream f("/proc/self/statm"); f>>total>>res; return res*(sysconf(_SC_PAGESIZE)/1024); }
#include "memory.inc"
struct SampleRSS {
    atomic<bool> running{true};
    atomic<long> peak{0};
    mutex lock;
    long intervalPeak=0;
    void record(long rss) {
        lock_guard<mutex> guard(lock);
        peak.store(max(peak.load(),rss));
        intervalPeak=max(intervalPeak,rss);
    }
    void resetInterval() {lock_guard<mutex> guard(lock);intervalPeak=rssKiB();}
    long readInterval(){lock_guard<mutex> guard(lock);return max(intervalPeak,rssKiB());}
    thread worker;
    SampleRSS():worker([this]{ while(running){ record(rssKiB()); this_thread::sleep_for(chrono::milliseconds(20)); } }){}
    ~SampleRSS(){running=false;worker.join();}
};

struct Runner {
    HEController& he;
    HEContext cc;
    StandardController standard;
    PlainBank bank;
    fs::path keyDir;
    string mode,stage="prefix",weights,loaded;
    ostream& trace;
    bool dry=true;
    SampleRSS* monitor=nullptr;
    int boots=0;
    uint64_t observedPayload=0; size_t observedLive=0;
    void sampleLive(const vector<Ctext>& values,const vector<Ctext>& other={}) {
        if(dry)return;
        set<const void*> seen; uint64_t bytes=0;
        for(const auto* group:{&values,&other}) for(const auto& x:*group)
            if(x&&seen.insert(x.get()).second)bytes+=cipherBytes(x);
        observedPayload=max(observedPayload,bytes); observedLive=max(observedLive,seen.size());
    }
    SlotLayout lanes;
    Runner(HEController& h,HEContext c,string m,string w,fs::path d,ostream& o):
        he(h),cc(c),standard(c),bank(c,d),mode(m),weights(w),trace(o){}
    void event(string op,string name,Clock::time_point start,int feature=0) {
        if(!dry) trace<<stage<<','<<op<<','<<name<<','<<lanes.count<<','<<lanes.stride<<','<<feature
                      <<','<<setprecision(12)<<elapsedSeconds(start)<<','<<rssKiB()<<",0\n";
    }
    void keys(string file) {
        if(loaded==file) return;
        auto t=Clock::now();
        loadLayerKeys(cc,keyDir,file);
        loaded=file; event("keys",file,t);
    }
    Ctext boot(Ctext x,string name) {
        auto t=Clock::now(); auto y=he.bootstrap_function(x,1);
        if(!dry) ++boots;
        event("bootstrap",name,t); return y;
    }
    Ptext mask(string name,int level,int n,const function<double(int)>& fn) {
        return bank.get(name,lanes,level,[&]{Values v(n);for(int i=0;i<n;++i)v[i]=fn(i);return v;});
    }
    Ptext first(int n,int level) {
        return mask("first"+to_string(n),level,n,[](int){return 1.;});
    }
    Ctext rotate(Ctext x,int step){return dry || step==0 ? x:cc->EvalRotate(x,step);}
    map<double,vector<double>> activationCoefficients;
    Ctext relu(Ctext x,double scale,int n,string name) {
        auto t=Clock::now();
        if(scale>1) x=cc->EvalMult(x,mask(name+"_scale",0,n,[=](int){return 1./scale;}));
        else scale=1.;
        auto coefficients=activationCoefficients.find(scale);
        if(coefficients==activationCoefficients.end()) {
            if(!dry)throw logic_error("missing offline ReLU coefficients");
            auto values=EvalChebyshevCoefficients([=](double v){return v<0?0.:v*scale;},-1.,1.,59);
            coefficients=activationCoefficients.emplace(scale,std::move(values)).first;
        }
        auto y=cc->EvalChebyshevSeries(x,coefficients->second,-1.,1.);
        event("relu",name,t,n); return y;
    }
    Ctext down(Ctext x,int width,int cin,string name) {
        auto t=Clock::now();
        int area=width*width, w=width/2, a=w*w, n=cin*area, level=x->GetLevel();
        string tag="down"+to_string(width)+"_"+to_string(cin);
        auto zero=cc->EvalMult(x,mask(tag+"_zero",level,n,[](int){return 0.;}));
        auto r=cc->EvalMult(x,mask(tag+"_even",level,n,[=](int i){
            int j=i%area;return double((j/width)%2==0&&(j%width)%2==0);}));
        for(int s=1;(1<<s)<w;++s) {
            int p=1<<s;
            r=cc->EvalMult(cc->EvalAdd(r,rotate(r,p/2)),
                           mask(tag+"_bin"+to_string(p),level,n,[=](int i){return double(((i%area)/p)%2==0);}));
        }
        r=cc->EvalAdd(r,rotate(r,w/2));
        auto rows=zero->Clone();
        for(int row=0;row<w;++row) {
            auto m=mask(tag+"_row"+to_string(row),level,n,[=](int i){return double((i%area)/w==row);});
            rows=cc->EvalAdd(rows,cc->EvalMult(r,m));
            if(row+1<w) r=rotate(r,2*width-w);
        }
        auto out=zero->Clone();
        for(int ch=0;ch<cin;++ch) {
            auto m=mask(tag+"_ch"+to_string(ch),level,n,[=](int i){return double(i/a==ch);});
            out=cc->EvalAdd(out,cc->EvalMult(rows,m));
            if(ch+1<cin) rows=rotate(rows,area-a);
        }
        event("downsample",name,t,cin*a);return out;
    }
    // Match the official spatial kernel padding, including channel-edge masks.
    void prepareWeights(string id,string name,int w,int cin,int cout,bool shortcut,int level) {
        if(!dry||!bank.preparedLayers.insert(id).second)return;
        auto marker=bank.dir/(id+".ready");
        if(fs::exists(marker)) {
            for(int ch=0;ch<cout;++ch) bank.diskBytes+=fs::file_size(bank.dir/(id+"_"+to_string(ch)+".bin"));
            return;
        }
        auto raw=load_weights(weights+name+"_weight.csv",cout,cin,3,3);
        vector<vector<double>> shortWeights;
        if(shortcut) shortWeights=load_fc_weights(weights+name.substr(0,name.size()-6)+"_shortcut_weight.csv",cout,cin);
        int area=w*w;
        for(int ch=0;ch<cout;++ch) {
            vector<Ptext> pts;
            for(int ky=0;ky<3;++ky) for(int kx=0;kx<3;++kx) {
                Values v(cin*area);
                for(int c=0;c<cin;++c)for(int j=0;j<area;++j) {
                    int y=j/w+ky-1, x=j%w+kx-1;
                    if(y>=0&&y<w&&x>=0&&x<w) v[c*area+j]=raw[ch][c][ky][kx];
                }
                pts.push_back(bank.encode(lanes.repeat(v),level));
            }
            if(shortcut) {
                Values v(cin*area);
                for(int c=0;c<cin;++c)fill_n(v.begin()+c*area,area,shortWeights[ch][c]);
                pts.push_back(bank.encode(lanes.repeat(v),level));
            }
            bank.save(id,ch,pts);
        }
        ofstream ready(marker);
        ready<<cout<<'\n';
        if(!ready) throw runtime_error("cannot mark encoded layer ready");
    }
    Ptext bias(string name,int area,int level) {
        return bank.get(name+"_bias",lanes,level,[&]{
            auto b=load_bias(weights+name+"_bias.csv"); Values v;
            for(double val:b) v.insert(v.end(),area,val);
            return v;
        });
    }
    pair<Ctext,Ctext> conv(Ctext x,string name,int w,int cin,int cout,bool transition=false) {
        auto t=Clock::now(); int area=w*w, outArea=transition?area/4:area, level=x->GetLevel();
        string id=PlainBank::layerId(name,lanes,level);
        prepareWeights(id,name,w,cin,cout,transition,level);
        auto clean=first(area,level);
        auto b=bias(name,outArea,transition?1:level);
        Ptext scBias,outMask;
        if(transition) {
            scBias=bias(name.substr(0,name.size()-6)+"_shortcut",outArea,1);
            outMask=first(cin*outArea,level);
        }
        vector<Ctext> spatial;
        if(!dry) {
            auto digits=cc->EvalFastRotationPrecompute(x);
            auto fast=[&](int n){return cc->EvalFastRotation(x,n,cc->GetCyclotomicOrder(),digits);};
            auto left=fast(-1),right=fast(1);
            spatial={rotate(left,-w),fast(-w),rotate(right,-w),left,x,right,
                     rotate(left,w),fast(w),rotate(right,w)};
        }
        Ctext result,scResult; double nested=0;
        int groupSize=transition?cin:cout, groups=cout/groupSize;
        for(int g=0;g<(dry?1:groups);++g) {
            Ctext placed,scPlaced;
            for(int i=(dry?0:groupSize-1);i>=0;--i) {
                Ctext mac,scMac;
                if(dry) {
                    // Metadata-only path used before the measurement. Rotations and equal-level
                    // sums preserve levels. Model the actual products and rescalings exactly.
                    mac=cc->EvalMult(x,clean);
                    if(transition)scMac=cc->EvalMult(x,clean);
                } else {
                    auto pts=bank.read(id,g*groupSize+i,transition?10:9,level);
                    vector<Ctext> terms(9);
                    for(int j=0;j<9;++j)terms[j]=cc->EvalMult(spatial[j],pts[j]);
                    sampleLive(spatial,terms);
                    mac=cc->EvalAddMany(terms);
                    if(transition)scMac=cc->EvalMult(x,pts[9]);
                    auto channelSum=[&](Ctext val) {
                        vector<Ctext> v(cin);v[0]=val;
                        for(int j=1;j<cin;++j)v[j]=rotate(v[j-1],area);
                        sampleLive(spatial,v);
                        return cc->EvalAddMany(v);
                    };
                    mac=channelSum(mac);if(transition)scMac=channelSum(scMac);
                }
                mac=cc->EvalMult(mac,clean);
                placed=placed?cc->EvalAdd(rotate(placed,-area),mac):mac;
                if(transition) {
                    scMac=cc->EvalMult(scMac,clean);
                    scPlaced=scPlaced?cc->EvalAdd(rotate(scPlaced,-area),scMac):scMac;
                }
            }
            if(transition) {
                auto dt=Clock::now();
                placed=cc->EvalMult(down(placed,w,cin,name),outMask);
                scPlaced=cc->EvalMult(down(scPlaced,w,cin,name+"_shortcut"),outMask);
                nested+=elapsedSeconds(dt);
            }
            result=result?cc->EvalAdd(result,rotate(placed,-g*cin*outArea)):placed;
            if(transition)scResult=scResult?cc->EvalAdd(scResult,rotate(scPlaced,-g*cin*outArea)):scPlaced;
        }
        result=cc->EvalAdd(result,b);
        if(transition)scResult=cc->EvalAdd(scResult,scBias);
        // Exclude nested downsample timings from this category.
        event("conv",name,t+chrono::duration_cast<Clock::duration>(chrono::duration<double>(nested)),cout*outArea);
        return {result,scResult};
    }
    Ctext block(Ctext x,int s,int b) {
        int cout=16<<(s-1),width=32>>(s-1);
        bool tr=s>1&&b==1;
        string name="layer"+to_string(s)+"_block"+to_string(b);
        Ctext res=x;
        if(tr) {keys("layer"+to_string(s)+".bin"); x=boot(x,name+"_input");}
        auto outputs=conv(x,name+"_conv1",tr?2*width:width,tr?cout/2:cout,cout,tr);
        auto y=outputs.first;if(tr)res=outputs.second;
        if(!(s==1&&b==1))y=boot(y,name+"_conv1");
        int n=cout*width*width;
        y=relu(y,relu_scales::ceil_scale(relu_scales::resnet20_scale(name,1)),n,name+"_1");
        y=conv(y,name+"_conv2",width,cout,cout).first;
        y=cc->EvalAdd(y,res);
        y=boot(y,name+"_sum");
        return relu(y,relu_scales::ceil_scale(relu_scales::resnet20_scale(name,2)),n,name+"_2");
    }

    int earlyStride=0, lateStride=0;
    Ctext prefix(Ctext x) {
        stage="prefix";lanes={1,slots};keys("layer1.bin");
        x=conv(x,"layer0_conv1",32,3,16).first;
        x=relu(x,relu_scales::ceil_scale(relu_scales::resnet20_scale("layer0")),slots,"stem");
        for(int b=1;b<=3;++b)x=block(x,1,b);
        x=block(x,2,1);return x;
    }
#include "merge.inc"
    Ctext join(Ctext a, Ctext b, int oldCount, int newStride) {
        a = pack(a, b, oldCount, newStride);
        // Lane masks consume one CKKS level. Refresh once for the merged lanes
        // before the following block's two plaintext multiplications.
        return boot(a,"after_join_"+to_string(lanes.count)+"x"+to_string(newStride));
    }
    Ctext mid(Ctext x,SlotLayout layout) {
        stage="middle";lanes=layout;keys("layer2.bin");
        x=block(x,2,2);x=block(x,2,3);x=block(x,3,1);return x;
    }
    Ctext mergeOutputs(const vector<Ctext>& values,const Ptext& selector) {
        Ctext out=cc->EvalMult(values.front(),selector);
        for(size_t i=1;i<values.size();++i)
            out=cc->EvalAdd(out,rotate(cc->EvalMult(values[i],selector),-static_cast<int>(i)));
        return out;
    }
#include "packed_head.inc"
    vector<Ctext> suffix(Ctext x,SlotLayout layout) {
        stage="suffix";lanes=layout;keys("layer3.bin");
        x=block(x,3,2);x=block(x,3,3);x=boot(x,"before_gap");
        return {packedHead(x,layout)};
    }
    template<class F>
    auto segment(const string& name, SlotLayout layout, F run) {
        auto start=Clock::now();
        if(monitor)monitor->resetInterval();
        auto result=run();
        if(!dry) trace<<"plan,span,"<<name<<','<<layout.count<<','<<layout.stride<<",0,"
                      <<setprecision(12)<<elapsedSeconds(start)<<','<<rssKiB()<<','<<monitor->readInterval()<<'\n';
        return result;
    }
    vector<Ctext> forward(const vector<Ctext>& input) {
        bool early=earlyStride!=0;
        bool late=lateStride!=0;
        int batch=(early?2:1)*(late?2:1);
        vector<Ctext> output;
        for(size_t offset=0;offset<input.size();offset+=batch) {
            vector<Ctext> afterMid;
            for(int group=0;group<(late?2:1);++group) {
                int idx=offset+group*(early?2:1);
                auto a=segment("prefix",{1,slots},[&]{return prefix(input.at(idx));});
                if(early) {
                    auto b=dry?a:segment("prefix",{1,slots},[&]{return prefix(input.at(idx+1));});
                    a=segment("join_stage2",{2,earlyStride},[&]{return join(a,b,1,earlyStride);});
                }
                auto ls=early?SlotLayout{2,earlyStride}:SlotLayout{1,slots};
                afterMid.push_back(segment("middle",ls,[&]{return mid(a,ls);}));
                if(dry&&late){afterMid.push_back(afterMid.back());break;}
            }
            sampleLive(input,afterMid);
            auto x=afterMid[0];auto layout=lanes;
            if(late) {x=segment("join_stage3",{2*layout.count,lateStride},[&]{return join(x,afterMid[1],layout.count,lateStride);});layout=lanes;}
            auto out=segment("suffix_and_head",layout,[&]{return suffix(x,layout);});output.insert(output.end(),out.begin(),out.end());
            if(dry)break;
        }
        return output;
    }
};

