#include "fheon/core/HEController.h"
#include "ReluScales.h"
#include "math/chebyshev.h"
#include <array>
#include <filesystem>
#include <iomanip>
#include <map>
#include <sys/resource.h>
#include "lenet5_packing.h"
#include "network_routes.generated.h"
#include <charconv>
#include <string_view>

using namespace fheon;
using namespace lbcrypto;
using namespace std;
namespace fs = std::filesystem;
using Clock = chrono::steady_clock;
using Values = vector<double>;
constexpr int slotCount = chapter3_routes::network_lenet5.slots;

struct Layout {
    int count;
    int stride;
};

struct Model {
    HEController& he;
    HEContext cc;
    fs::path weights;
    Layout layout{1,slotCount};
    map<string,Ptext> plaintexts;
    map<double,Values> coefficients;
    bool preparing = true;

    Ptext plain(const string& name,int level,const Values& base,Layout placement) {
        if(placement.count*placement.stride>slotCount || int(base.size())>placement.stride)
            throw logic_error("LeNet5 plaintext exceeds lane capacity");
        const string id=name+"_"+to_string(level)+"_"+to_string(placement.count)+"_"+to_string(placement.stride);
        auto old=plaintexts.find(id);
        if(old!=plaintexts.end())return old->second;
        if(!preparing)throw logic_error("missing prepared plaintext "+id);
        Values slots(slotCount);
        for(int lane=0;lane<placement.count;++lane)
            copy(base.begin(),base.end(),slots.begin()+lane*placement.stride);
        auto pt=cc->MakeCKKSPackedPlaintext(slots,1,level,nullptr,slotCount);
        return plaintexts.emplace(id,pt).first->second;
    }

    Ptext mask(const string& name,int level,int n,double value=1.) {
        return plain(name,level,preparing ? Values(n,value) : Values{},layout);
    }

    Ctext rotate(Ctext x,int shift) {
        if(shift < -slotCount/2)shift+=slotCount;
        if(shift==-slotCount/2)shift=slotCount/2;
        return shift?cc->EvalRotate(x,shift):x;
    }

    Ctext activate(Ctext x,const string& layer,int n) {
        const double scale=relu_scales::lenet5_scale(layer);
        auto found=coefficients.find(scale);
        if(found==coefficients.end()){
            if(!preparing)throw logic_error("missing prepared ReLU coefficients");
            found=coefficients.emplace(scale,EvalChebyshevCoefficients(
                [=](double v){return max(0.,v)*scale;},-1.,1.,59)).first;
        }
        x=cc->EvalMult(x,mask(layer+"_scale",0,n,1./scale));
        return cc->EvalChebyshevSeries(x,found->second,-1.,1.);
    }

    Ctext conv(Ctext x,const string& name,int width,int in,int out) {
        const int area=width*width, output=width-4, outArea=output*output;
        const int level=x->GetLevel();
        vector<vector<vector<Values>>> weightsByChannel;
        if(preparing)weightsByChannel=load_weights((weights/(name+"_weight.csv")).string(),out,in,5,5);
        vector<Ctext> taps;
        for(int y=0;y<5;++y){
            if(y)x=rotate(x,width);
            for(int k=0;k<5;++k)taps.push_back(rotate(x,k));
        }
        auto firstChannel=mask(name+"_channel",level,area);
        auto firstRow=mask(name+"_row",level,output);
        Ctext result;
        for(int j=out-1;j>=0;--j){
            vector<Ctext> products;
            for(int k=0;k<25;++k){
                Values coeff;
                if(preparing){
                    coeff.resize(in*area);
                    for(int c=0;c<in;++c)
                        fill_n(coeff.begin()+c*area,area,weightsByChannel[j][c][k/5][k%5]);
                }
                auto pt=plain(name+"_w"+to_string(j)+"_"+to_string(k),level,coeff,layout);
                products.push_back(cc->EvalMult(taps[k],pt));
            }
            auto values=cc->EvalAddMany(products);
            auto apply=values;
            for(int c=1;c<in;++c){
                apply=rotate(apply,area);
                values=cc->EvalAdd(values,apply);
            }
            values=cc->EvalMult(values,firstChannel);
            vector<Ctext> rows;
            for(int y=0;y<output;++y){
                if(y)values=rotate(values,width);
                rows.push_back(cc->EvalMult(values,firstRow));
            }
            auto channel=rows.back();
            for(int y=output-2;y>=0;--y)channel=cc->EvalAdd(rotate(channel,-output),rows[y]);
            result=result?cc->EvalAdd(rotate(result,-outArea),channel):channel;
        }
        Values bias;
        if(preparing)for(double v:load_bias((weights/(name+"_bias.csv")).string()))
            bias.insert(bias.end(),outArea,v);
        auto pt=plain(name+"_bias",result->GetLevel(),bias,layout);
        return cc->EvalAdd(result,pt);
    }

    Ctext pool(Ctext x,int width,int channels) {
        const int n=width/2, area=width*width, dst=n*n;
        const string tag="pool"+to_string(width);
        auto columnSum=cc->EvalAdd(x,rotate(x,1));
        auto input=cc->EvalAdd(columnSum,rotate(columnSum,width));
        const auto compact=[&](Ctext src,int count,int step,const string& axis,auto selector){
            Ctext sum;
            for(int i=0;i<count;++i){
                auto pt=plain(tag+axis+to_string(i),src->GetLevel(),preparing?selector(i):Values{},layout);
                auto kept=rotate(cc->EvalMult(src,pt),i*step);
                sum=sum?cc->EvalAdd(sum,kept):kept;
            }
            return sum;
        };
        auto columns=compact(input,n,1,"x",[&](int col){
            Values v(channels*area);
            for(int c=0;c<channels;++c)for(int row=0;row<n;++row)
                v[c*area+2*row*width+2*col]=.25;
            return v;
        });
        auto rows=compact(columns,n,2*width-n,"y",[&](int row){
            Values v(channels*area);
            for(int c=0;c<channels;++c)fill_n(v.begin()+c*area+2*row*width,n,1.);
            return v;
        });
        return compact(rows,channels,area-dst,"c",[&](int c){
            Values v(channels*area);fill_n(v.begin()+c*area,dst,1.);return v;
        });
    }

    Ctext compact(Ctext x,Layout source,int stride,int valid) {
        // Bootstrapping and activation may leave the unused slots nonzero.
        // Mask the live support even for the first cut; only multi-lane moves are compaction.
        auto extract=[&](int from,int length){
            Values v;
            if(preparing){v.resize(from+length);fill_n(v.begin()+from,length,1.);}
            auto pt=plain("keep_"+to_string(from)+"_"+to_string(length),x->GetLevel(),v,{1,slotCount});
            return cc->EvalMult(x,pt);
        };
        return compactLanes(source.count,source.stride,stride,valid,extract,
                            [&](Ctext y,int step){return rotate(y,step);},
                            [&](Ctext a,Ctext b){return cc->EvalAdd(a,b);});
    }

    Ctext gatherDirect4(const vector<Ctext>& inputs, Layout target, int valid) {
        if (inputs.size() != 4 || target.count != 4 || valid <= 0 || valid > target.stride
                || target.stride > slotCount / target.count)
            throw logic_error("invalid four-input gather layout");
        // Each source is a single image. Place each isolated support directly in its final lane.
        Ctext packed;
        for (size_t i = 0; i < inputs.size(); ++i) {
            Values maskValues;
            if (preparing) maskValues.assign(valid, 1.);
            auto pt = plain("gather_direct4_" + to_string(valid), inputs[i]->GetLevel(),
                            maskValues, {1, slotCount});
            auto part = rotate(cc->EvalMult(inputs[i], pt), -static_cast<int>(i) * target.stride);
            packed = packed ? cc->EvalAdd(packed, part) : part;
        }
        layout = target;
        return packed;
    }

    Ctext dense(Ctext x,const string& name,int in,int out) {
        const int level=x->GetLevel();
        vector<Values> coeff;
        Values bias;
        if(preparing){
            coeff=load_fc_weights((weights/(name+"_weight.csv")).string(),out,in);
            bias=load_bias((weights/(name+"_bias.csv")).string());
        }
        Ctext result;
        for(int j=out-1;j>=0;--j){
            auto w=plain(name+"_w"+to_string(j),level,preparing?coeff[j]:Values{},layout);
            auto y=cc->EvalMult(x,w);
            for(int step=1;step<in;step*=2)y=cc->EvalAdd(y,rotate(y,step));
            y=cc->EvalMult(y,mask("fc_select",y->GetLevel(),1));
            result=result?cc->EvalAdd(rotate(result,-1),y):y;
        }
        auto pt=plain(name+"_bias",result->GetLevel(),bias,layout);
        return cc->EvalAdd(result,pt);
    }

};
vector<int> rotations() {
    set<int> keys{1,2,3,4,8,16,32,64,128,28,12,144,-24,-8,-576,-64,-1,-1024,2048,1024,768,-512,-256,256};
    for(auto [w,c]:{pair{24,6},pair{8,16}}){
        const int n=w/2;keys.insert(w);
        for(int j=1;j<n;++j){keys.insert(j);keys.insert(j*(2*w-n));}
        for(int j=1;j<c;++j)keys.insert(j*(w*w-n*n));
    }
    return {keys.begin(),keys.end()};
}

#include <functional>

using chapter3_routes::Route;

void requireCompatible(const Ctext& reference, const Ctext& value) {
    const double a = reference->GetScalingFactor(), b = value->GetScalingFactor();
    if (reference->GetCryptoContext() != value->GetCryptoContext()
            || reference->GetKeyTag() != value->GetKeyTag()
            || reference->GetLevel() != value->GetLevel()
            || reference->GetNoiseScaleDeg() != value->GetNoiseScaleDeg()
            || !isfinite(a) || !isfinite(b) || a <= 0 || b <= 0
            || abs(a - b) > 1e-9 * max(a, b))
        throw runtime_error("incompatible CKKS context, key, level or scale at merge");
}

void recordCipher(ostream* stream, const string& boundary, const char* op, int index,
                  Layout layout, const Ctext& value) {
    if (!stream) return;
    const double scale = value->GetScalingFactor();
    const auto towers = value->GetElements().at(0).GetNumOfElements();
    if (!isfinite(scale) || scale <= 0 || towers == 0 || value->GetNoiseScaleDeg() == 0)
        throw runtime_error("invalid CKKS metadata at " + boundary);
    *stream << boundary << ',' << op << ',' << index << ',' << layout.count << ',' << layout.stride
            << ',' << value->GetLevel() << ',' << value->GetNoiseScaleDeg() << ',' << scale << ',' << towers << '\n';
}

const Route& readRoute(string_view value) {
    int bits = 0;
    auto end = value.data() + value.size();
    const auto parsed = from_chars(value.data(), end, bits);
    if (parsed.ec != errc{} || parsed.ptr != end || bits < 0)
        throw runtime_error("invalid LeNet5 route bits");
    const auto* route = chapter3_routes::findRoute("lenet5", bits);
    if (!route || route->phase_count != 3 || route->network->slots != slotCount)
        throw runtime_error("unknown or incompatible LeNet5 route");
    return *route;
}


Ctext forwardAuto(Model& m,const vector<Ctext>& input,const Route& route,ostream* ops,ostream* diagnostics=nullptr) {
    if (input.size()!=static_cast<size_t>(route.images))throw logic_error("unexpected LeNet5 batch size");
    const auto* layouts=route.phase_layouts;
    auto timed=[&](string op,string layer,int features,auto fn) {
        auto t=Clock::now();auto result=fn();
        if(ops)*ops<<"forward,"<<op<<','<<layer<<','<<m.layout.count<<','<<m.layout.stride
                   <<','<<features<<','<<chrono::duration<double>(Clock::now()-t).count()<<'\n';
        return result;
    };
    // Each group is formed from adjacent samples at the same boundary.
    function<Ctext(int,int)> evaluate=[&](int phase,int offset)->Ctext {
        auto current=layouts[phase];
        if(phase==0) {
            m.layout={1,slotCount};
            auto x=timed("conv","conv1",3456,[&]{return m.conv(input.at(offset),"conv1",28,1,6);});
            x=timed("relu","conv1",3456,[&]{return m.activate(x,"conv1",3456);});
            return timed("pool","pool1",864,[&]{return m.pool(x,24,6);});
        }
        const auto prior = layouts[phase-1];
        auto x=evaluate(phase-1,offset);
        if(current.count>prior.count) {
            const string name="pool"+to_string(phase);
            if (!route.merges) throw logic_error("missing LeNet5 merges");
            const auto* end = route.merges + route.merge_count;
            const auto* step = find_if(route.merges, end,
                                       [=](const auto& m){return m.stage_index == phase-1;});
            if (step == end || name != step->after || step->old_count != prior.count
                    || step->old_stride != prior.stride || step->count != current.count
                    || step->stride != current.stride || step->count != step->fanin * prior.count)
                throw logic_error("merge does not match LeNet5 phase layout");
            Layout source{prior.count,prior.stride};
            Layout target{current.count,current.stride};
            vector<Ctext> group{x};
            for (int i = 1; i < step->fanin; ++i)
                group.push_back(evaluate(phase-1,offset+i*prior.count));
            for (size_t i = 0; i < group.size(); ++i) {
                requireCompatible(group.front(), group[i]);
                recordCipher(diagnostics,name,"input",static_cast<int>(i),source,group[i]);
            }
            m.layout=source;
            if (step->fanin==4 && phase==1 && prior.count==1) {
                x=timed("merge_direct4",name,step->output_slots,
                        [&]{return m.gatherDirect4(group,target,step->output_slots);});
            } else if (step->fanin==2) {
                auto clean=[&](Ctext z){return timed(prior.count==1?"isolate":"compact",name,step->output_slots,
                    [&]{return m.compact(z,source,current.stride,step->output_slots);});};
                auto a=clean(group[0]);
                auto b=clean(group[1]);
                requireCompatible(a,b);
                m.layout=target;
                x=timed("merge",name,step->output_slots,[&]{
                    return mergeLanes(a,b,prior.count,current.stride,
                        [&](Ctext z,int shift){return m.rotate(z,shift);},
                        [&](Ctext a,Ctext b){return m.cc->EvalAdd(a,b);});
                });
            } else {
                throw logic_error("unsupported LeNet5 merge fanin");
            }
            recordCipher(diagnostics,name,"packed",0,target,x);
            x=timed("bootstrap","after_join_"+name,step->output_slots,[&]{return m.he.bootstrap_function(x,1);});
            recordCipher(diagnostics,name,"refreshed",0,target,x);
        }
        m.layout={current.count,current.stride};
        if(phase==1) {
            x=timed("conv","conv2",1024,[&]{return m.conv(x,"conv2",12,6,16);});
            x=timed("bootstrap","conv2",1024,[&]{return m.he.bootstrap_function(x,1);});
            x=timed("relu","conv2",1024,[&]{return m.activate(x,"conv2",1024);});
            x=timed("bootstrap","before_pool2",1024,[&]{return m.he.bootstrap_function(x,1);});
            x=timed("pool","pool2",256,[&]{return m.pool(x,8,16);});
        }
        return x;
    };
    auto x=evaluate(2,0);
    int widths[]={256,120,84,10};
    for(int i=0;i<3;++i) {
        auto name="fc"+to_string(i+1);
        x=timed("fc",name,widths[i+1],[&]{return m.dense(x,name,widths[i],widths[i+1]);});
        if(i<2) {
            x=timed("bootstrap",name,widths[i+1],[&]{return m.he.bootstrap_function(x,1);});
            x=timed("relu",name,widths[i+1],[&]{return m.activate(x,name,widths[i+1]);});
        }
    }
    return x;
}
int main(int argc,char** argv) try {
    if (argc==3 && string_view(argv[1])=="--check-plan") {
        const auto& route = readRoute(argv[2]);
        for (size_t i=0; i<route.phase_count; ++i)
            cout<<route.phase_layouts[i].count<<' '<<route.phase_layouts[i].stride<<'\n';
        return 0;
    }
    bool diagnosticMode = argc==7 && string_view(argv[6])=="--diagnostics";
    if(argc!=6 && !diagnosticMode)
        throw runtime_error("expected WEIGHTS_ROOT MNIST_IMAGES OUTPUT ROUTE_BITS START_INDEX [--diagnostics]");
    auto& route = readRoute(argv[4]);
    auto middle=route.phase_layouts[route.phase_count-1];
    const fs::path root=fs::absolute(argv[1]), inputFile=fs::absolute(argv[2]),out=fs::absolute(argv[3]);
    string_view startValue(argv[5]);
    int start=0;
    auto end=startValue.data()+startValue.size();
    const auto parsed=from_chars(startValue.data(),end,start);
    if(parsed.ec!=errc{} || parsed.ptr!=end || start<0 || start>10000-middle.count)
        throw runtime_error("invalid MNIST start index");
    if(!fs::is_regular_file(inputFile))throw runtime_error("MNIST image file does not exist");
    if(!fs::create_directory(out))throw runtime_error("output directory already exists");
    cout<<"route="<<route.route_id<<" bits="<<route.bits<<" images="<<route.images
        <<" sha256="<<route.route_fingerprint<<" config_sha256="<<route.network->config_fingerprint<<endl;
    int count=0,size=0;
    auto raw=read_mnist_images(inputFile.string(),count,size);
    if(count<start+middle.count || size!=784) throw runtime_error("invalid MNIST data");
    vector<Values> images;
    for(int i=0;i<middle.count;++i)images.push_back(read_single_mnist_image(raw[start+i],size));
    clear_mnist_images(raw,count);
    const auto keyStart=Clock::now();
    HEContext cc;HEController he(cc);HEController::HEConfig config;
    config.ringDim=13; config.numSlots=12; config.mlevelBootstrap=10;
    config.dcrtBits=46;config.firstMod=50;config.numDigits=2;config.levelBudget={4,4};
    config.keysFolder=(out/"private-context").string();config.serialize=false;
    config.contextBootstrapKeys=false;config.contextSumKeys=false;
    utils::verbose_level=0;he.load_context(config,false);cc=he.getContext();
    if(cc->GetRingDimension()!=2*slotCount || cc->GetEncodingParams()->GetBatchSize()!=slotCount)
        throw runtime_error("unexpected LeNet5 ring or slot count");
    he.generate_bootstrapping_and_rotation_keys(rotations(),12,"rotation_keys.bin",false,false);
    const double keySeconds=chrono::duration<double>(Clock::now()-keyStart).count();
    Model m{he,cc,root/"weights/lenet5",{1,slotCount},{},{},true};
    auto offlineStart=Clock::now();
    Values zeros(784);
    auto zero=he.encrypt_input(zeros,false);
    forwardAuto(m,vector<Ctext>(middle.count,zero),route,nullptr);
    zero.reset();m.preparing=false;
    double offline=chrono::duration<double>(Clock::now()-offlineStart).count();
    auto encryptStart=Clock::now();
    vector<Ctext> inputs; for(auto& img:images)inputs.push_back(he.encrypt_input(img,false));
    double encryption=chrono::duration<double>(Clock::now()-encryptStart).count();
    ofstream ops(out/"ops.csv");ops<<"stage,op,layer,K,stride,S,seconds\n"<<setprecision(12);
    ofstream diagnostics;
    if (diagnosticMode) {
        diagnostics.open(out/"ckks.csv");
        diagnostics<<"boundary,op,cipher_index,K,stride,level,noise_scale_degree,scale,towers\n"<<setprecision(17);
        if(!diagnostics)throw runtime_error("cannot write diagnostics");
    }
    const auto t=Clock::now();
    auto output=forwardAuto(m,inputs,route,&ops,diagnosticMode?&diagnostics:nullptr);
    const double forwardSeconds=chrono::duration<double>(Clock::now()-t).count();
    recordCipher(diagnosticMode?&diagnostics:nullptr,"head","output",0,{middle.count,middle.stride},output);
    auto decodeStart=Clock::now();
    int length=(middle.count-1)*middle.stride+10;
    auto data=he.decrypt_data(output,length)->GetRealPackedValue();
    const double decryptionSeconds=chrono::duration<double>(Clock::now()-decodeStart).count();
    ops<<"tail,decode,client_logits,"<<middle.count<<','<<middle.stride<<",10,"
       <<decryptionSeconds<<'\n';
    if(data.size()<static_cast<size_t>(length))throw runtime_error("short packed output");
    ofstream logits(out/"logits.csv");logits<<"image,prediction";
    for(int j=0;j<10;++j)logits<<",logit"<<j;
    logits<<'\n'<<setprecision(12);
    for(int i=0;i<middle.count;++i){
        auto row=data.begin()+i*middle.stride;
        if(!all_of(row,row+10,[](double v){return isfinite(v);}))throw runtime_error("invalid scores");
        logits<<start+i<<','<<(max_element(row,row+10)-row);
        for(int j=0;j<10;++j)logits<<','<<row[j];
        logits<<'\n';
    }
    auto online=chrono::duration<double>(Clock::now()-t).count();
    struct rusage usage{};getrusage(RUSAGE_SELF,&usage);
    ofstream stats(out/"metrics.csv");
    stats<<"images,online_s,per_image_s,offline_s,encrypt_s,process_peak_KiB,output_decryptions,forward_s,key_loading_s,decryption_s\n"
         <<setprecision(12)<<middle.count<<','<<online<<','<<online/middle.count<<','<<offline
         <<','<<encryption<<','<<usage.ru_maxrss<<",1,"<<forwardSeconds<<','<<keySeconds<<','<<decryptionSeconds<<"\n";
    logits.close();
    ops.close();
    stats.close();
    if(diagnosticMode)diagnostics.close();
    if(!logits || !ops || !stats || (diagnosticMode && !diagnostics))
        throw runtime_error("failed to save LeNet5 results");
    return 0;
} catch(const exception& e) {cerr<<e.what()<<'\n';return 1;}

