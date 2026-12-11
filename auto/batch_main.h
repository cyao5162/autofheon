#pragma once
#include <array>
#include <iomanip>

// Each worker processes exactly one complete route from the chapter 3 scheduler.
inline vector<Values> readCifarBatch(const fs::path& file, int first, int count) {
    ifstream input(file, ios::binary);
    if (!input || first < 0 || count < 1 || int64_t(first)+count > int64_t(fs::file_size(file)/3073))
        throw runtime_error("CIFAR-10 range or input file is invalid");
    input.seekg(int64_t(first)*3073);
    const double mean[]={.4914,.4822,.4465}, sd[]={.2023,.1994,.2010};
    vector<Values> batch;
    for(int i=0;i<count;++i) {
        array<unsigned char,3073> record;
        if(!input.read(reinterpret_cast<char*>(record.data()),record.size()))
            throw runtime_error("short CIFAR-10 record");
        Values pixels(3072);
        for(size_t j=0;j<pixels.size();++j)
            pixels[j]=(record[j+1]/255.-mean[j/1024])/sd[j/1024];
        batch.push_back(move(pixels));
    }
    return batch;
}

template<class Model,class Extend,class Configure,class Forward>
int batchMain(int argc,char** argv,int maxBits,Extend extend,Configure configure,Forward forward,string model) try {
    if(argc!=7) throw runtime_error("usage: executable WEIGHTS_ROOT CIFAR_TEST_BIN KEY_DIR NEW_OUT CUT_BITS|extend FIRST_IMAGE");
    auto root=fs::absolute(argv[1]), file=fs::absolute(argv[2]), keys=fs::absolute(argv[3]), out=fs::absolute(argv[4]);
    string route=argv[5];
    int bits=route=="extend"?0:stoi(route), start=stoi(argv[6]);
    if(bits<0 || bits>maxBits || start<0) throw runtime_error("invalid cuts or first image");
    if(!fs::create_directory(out)) throw runtime_error("output directory already exists");
    const auto keyStart = Clock::now();
    HEContext cc;
    HEController he(cc);
    HEController::HEConfig cfg{};
    cfg.keysFolder=keys.string()+"/";
    utils::verbose_level=0;
    he.load_context(cfg,true);
    cc=he.getContext();
    if(cc->GetRingDimension()!=2*slots || cc->GetEncodingParams()->GetBatchSize()!=slots)
        throw runtime_error("expected 16384-slot reference context");
    const double keySeconds = elapsedSeconds(keyStart);
    if(route=="extend") {extend(he,cc,keys,out);return 0;}
    ofstream trace(out/"ops.csv");
    trace<<"stage,op,layer,K,stride,S,seconds,rss_KiB,phase_peak_KiB\n";
    Model r(he,cc,route,(root/"weights"/model).string()+"/",out/"encoded",trace);
    r.keyDir=keys;
    auto layout=configure(r,bits);
    auto images=readCifarBatch(file,start,layout.count);
    const auto preparationStart = Clock::now();
    Values zeros(3072);
    auto dummy=he.encrypt_input(zeros,false);
    forward(r,vector<Ctext>(layout.count,dummy));
    dummy.reset();
    auto prepared=r.bank.encodes;
    r.dry=false;
    r.bank.preparing=false;
    r.loaded.clear();
    const double preparationSeconds = elapsedSeconds(preparationStart);
    ofstream logits(out/"logits.csv");
    logits<<"image,prediction";
    for(int j=0;j<10;++j) logits<<",logit"<<j;
    logits<<'\n';
    double encryptionSeconds = 0, forwardSeconds = 0, decryptionSeconds = 0;
    {
        SampleRSS monitor;
        r.monitor=&monitor;
        vector<Ctext> batch;
        const auto encryptStart = Clock::now();
        for(auto& image:images) batch.push_back(he.encrypt_input(image,false));
        encryptionSeconds = elapsedSeconds(encryptStart);
        const auto forwardStart = Clock::now();
        auto encrypted=forward(r,batch);
        forwardSeconds = elapsedSeconds(forwardStart);
        if(encrypted.size()!=1 || r.bank.encodes!=prepared) throw runtime_error("packed output invariant");
        const auto decryptStart = Clock::now();
        auto pt=he.decrypt_data(encrypted.front(),(layout.count-1)*layout.stride+10);
        const auto& values=pt->GetRealPackedValue();
        decryptionSeconds = elapsedSeconds(decryptStart);
        for(int i=0;i<layout.count;++i){
            auto begin=values.begin()+i*layout.stride;
            logits<<start+i<<','<<(max_element(begin,begin+10)-begin);
            for(int j=0;j<10;++j){
                if(!isfinite(begin[j]))throw runtime_error("nonfinite logit");
                logits<<','<<setprecision(12)<<begin[j];
            }
            logits<<'\n';
        }
        r.monitor=nullptr;
    }
    logits.close();trace.close();
    if(!logits || !trace) throw runtime_error("failed to save inference results");
    fs::remove_all(out/"encoded");
    ofstream metrics(out/"metrics.csv");
    metrics<<"images,forward_s,offline_s,key_loading_s,encrypt_s,decryption_s,output_decryptions\n"
           <<setprecision(12)<<layout.count<<','<<forwardSeconds<<','<<preparationSeconds<<','
           <<keySeconds<<','<<encryptionSeconds<<','<<decryptionSeconds<<",1\n";
    metrics.close();
    if(!metrics) throw runtime_error("failed to save batch metrics");
    return 0;
} catch(const exception& e) {cerr<<"FAILED: "<<e.what()<<endl;return 1;}

