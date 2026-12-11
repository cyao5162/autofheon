#define CHAPTER3_KERNEL_TEST
#include "vgg_experiment.cpp"

void check(double actual,double expected,double tolerance,double& worst) {
    double err=abs(actual-expected);
    if(!isfinite(err)||err>tolerance) throw runtime_error("expected "+to_string(expected)+", got "+to_string(actual));
    worst=max(worst,err);
}

void checkBootstrap() {
    // A small testing ring keeps this functional test cheap. Production workers load
    // the model's serialized context instead. Use a nearly depleted input chain.
    constexpr uint32_t n=64;
    vector<uint32_t> budget={3,3};
    uint32_t depth=6+FHECKKSRNS::GetBootstrapDepth(budget,UNIFORM_TERNARY);
    CCParams<CryptoContextCKKSRNS> p;
    p.SetSecurityLevel(HEStd_NotSet);p.SetRingDim(4096);p.SetBatchSize(n);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetFirstModSize(59);p.SetScalingModSize(55);p.SetMultiplicativeDepth(depth);
    auto cc=GenCryptoContext(p);
    cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);cc->Enable(FHE);
    auto keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalBootstrapSetup(budget,{0,0},n);
    cc->EvalBootstrapKeyGen(keys.secretKey,n);
    Values v(n);for(size_t i=0;i<v.size();++i)v[i]=.01*(int(i)-31);
    auto x=cc->Encrypt(keys.publicKey,cc->MakeCKKSPackedPlaintext(v,1,depth-1,nullptr,n));
    HEController controller(cc);
    auto y=controller.bootstrap_function(x,1);
    if(y->GetLevel()>=x->GetLevel())throw runtime_error("bootstrap did not refresh levels");
    Ptext plain;cc->Decrypt(keys.secretKey,y,&plain);plain->SetLength(n);
    auto values=plain->GetRealPackedValue();double worst=0;
    for(size_t i=0;i<n;++i)check(values[i],v[i],.002,worst);
    cout<<"PASS bootstrap refreshed levels; max_abs="<<worst<<endl;
}

int main(int argc,char** argv) try {
    string which=argc==2?argv[1]:"all";
    auto run=[&](string name){return which=="all" || which==name;};
    char pattern[]="/tmp/fheon-auto-check-XXXXXX";
    char* path=mkdtemp(pattern);
    if(!path)throw runtime_error("mkdtemp");
    fs::path tmp(path);
    CCParams<CryptoContextCKKSRNS> cfg;
    cfg.SetBatchSize(slots);cfg.SetRingDim(2*slots);
    cfg.SetSecurityLevel(HEStd_NotSet);cfg.SetMultiplicativeDepth(13);
    cfg.SetScalingTechnique(FLEXIBLEAUTO);
    cfg.SetScalingModSize(45);cfg.SetFirstModSize(50);
    auto cc=GenCryptoContext(cfg);
    cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);
    auto pair=cc->KeyGen();
    cc->EvalMultKeyGen(pair.secretKey);
    cc->EvalRotateKeyGen(pair.secretKey,{-8192,-4096,4096,-4,-1,1,2,4,6,8,16,32,64,128,256,512,1024,2048});
    auto encrypt=[&](const Values& v){return cc->Encrypt(pair.publicKey,cc->MakeCKKSPackedPlaintext(v));};
    auto read=[&](Ctext x){Ptext p;cc->Decrypt(pair.secretKey,x,&p);p->SetLength(slots);return p->GetRealPackedValue();};
    HEController he(cc);
    ostringstream trace;
    VggRunner r(he,cc,"check",tmp.string()+"/",tmp/"cache",trace);
    if(run("layout")){
        vector<Ctext> four;
        for(int lane=0;lane<4;++lane){
            Values v(slots,3.);
            for(int j=0;j<4096;++j)v[j]=.1*(lane+1)+(j%13)*.001;
            four.push_back(encrypt(v));
        }
        r.dry=false;r.lanes={1,slots};
        auto a=r.pack(four[0],four[1],1,8192);
        r.lanes={1,slots};
        auto b=r.pack(four[2],four[3],1,8192);
        auto all=read(r.pack(a,b,2,4096));
        double worst=0;
        for(int i=0;i<slots;++i)check(all[i],.1*(1+i/4096)+(i%4096%13)*.001,1e-5,worst);
        auto three=r.compactMerge({four[0],four[1],four[2]},{1,slots},4096,8,
                                  [&](Ctext v,int n){return r.rotate(v,n);});
        auto sparse=read(three);
        for(int i=0;i<slots;++i){
            double expect=i/4096<3 && i%4096<8?.1*(1+i/4096)+(i%4096)*.001:0.;
            check(sparse[i],expect,1e-5,worst);
        }
        cout<<"PASS layout slots="<<slots<<" max_abs="<<worst<<endl;
    }
    if(run("parameters")){
        Values base={-.125,.25,0.,.5};
        auto pt=r.bank.get("rep",{4,4096},0,[&]{return base;});
        auto all=read(cc->EvalMult(encrypt(Values(slots,1.)),pt));
        double worst=0;
        for(int i=0;i<slots;++i)check(all[i],i%4096<4?base[i%4096]:0.,1e-5,worst);
        cout<<"PASS parameters slots="<<slots<<" max_abs="<<worst<<endl;
    }
    if(run("operators")){
        // Four distinct 4x4 images, edges and adjacent inactive slots deliberately nonzero.
        r.lanes={4,4096};
        Values values(slots,.75), kernel={.07,-.03,.02,.01,.04,-.08,.05,.09,-.02};
        for(int lane=0;lane<4;++lane)for(int i=0;i<16;++i)
            values[lane*4096+i]=.02*(i-8)+.05*lane;
        auto csv=[&](string name,const Values& numbers){
            ofstream f(tmp/name);
            for(size_t i=0;i<numbers.size();++i){if(i)f<<',';f<<setprecision(15)<<numbers[i];}
            f<<'\n';
        };
        csv("test_weight.csv",kernel);csv("test_bias.csv",{.11});
        Values twoKernels=kernel;
        twoKernels.insert(twoKernels.end(),kernel.begin(),kernel.end());
        csv("tiny_conv1_weight.csv",twoKernels);csv("tiny_conv1_bias.csv",{.11,.21});
        csv("tiny_shortcut_weight.csv",{.25,-.5});csv("tiny_shortcut_bias.csv",{.03,.04});
        Values weights(640),biases(10);
        for(int j=0;j<10;++j){biases[j]=.003*j;for(int c=0;c<64;++c)weights[64*j+c]=((c+3*j)%9-4)*.001;}
        csv("layer_fc_weight.csv",weights);csv("layer_fc_bias.csv",biases);
        auto x=encrypt(values);
        auto zero=encrypt(Values(slots,0.));
        r.loaded="fc_layer.bin";r.dry=true;
        r.conv(zero,"test",4,1,1);r.pool(zero,0,4,1);r.relu(zero,2,16,"test");
        r.conv(zero,"tiny_conv1",4,1,2,true);
        r.packedHead(zero,r.lanes);
        r.dry=false;r.bank.preparing=false;
        auto convolution=read(r.conv(x,"test",4,1,1).first);
        auto transition=r.conv(x,"tiny_conv1",4,1,2,true);
        auto strided=read(transition.first), shortcut=read(transition.second);
        auto pool=read(r.pool(x,0,4,1));
        auto relu=read(r.relu(x,2,16,"test"));
        double linearErr=0,reluErr=0;
        for(int lane=0;lane<4;++lane){
            int base=lane*4096;
            for(int y=0;y<4;++y)for(int col=0;col<4;++col){
                double sum=.11;
                for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
                    int iy=y+dy,ix=col+dx;
                    if(iy>=0&&iy<4&&ix>=0&&ix<4)sum+=kernel[(dy+1)*3+dx+1]*values[base+4*iy+ix];
                }
                check(convolution[base+4*y+col],sum,1e-5,linearErr);
                check(relu[base+4*y+col],max(0.,values[base+4*y+col]),.025,reluErr);
            }
            for(int y=0;y<2;++y)for(int col=0;col<2;++col){
                int j=base+8*y+2*col;
                check(pool[base+y*2+col],.25*(values[j]+values[j+1]+values[j+4]+values[j+5]),1e-5,linearErr);
                for(int ch=0;ch<2;++ch){
                    int dst=base+4*ch+y*2+col;
                    check(strided[dst],convolution[j]+.1*ch,1e-5,linearErr);
                    check(shortcut[dst],ch?.04-.5*values[j]:.03+.25*values[j],1e-5,linearErr);
                }
            }
        }
        auto head=read(r.packedHead(x,r.lanes));
        for(int lane=0;lane<4;++lane)for(int j=0;j<10;++j){
            double expect=biases[j];
            for(int c=0;c<64;++c){
                auto begin=values.begin()+4096*lane+64*c;
                expect+=weights[64*j+c]*accumulate(begin,begin+64,0.)/64.;
            }
            check(head[4096*lane+j],expect,1e-5,linearErr);
        }
        cout<<"PASS operators four lanes; max_linear_abs="<<linearErr<<" max_relu_abs="<<reluErr<<endl;
    }
    if(run("bootstrap"))checkBootstrap();
    fs::remove_all(tmp);
    return 0;
} catch(const exception& e){cerr<<"FAIL "<<e.what()<<endl;return 1;}

