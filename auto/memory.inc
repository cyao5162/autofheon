// Keep this deserialized CKKS context registered when swapping evaluation keys.
void loadLayerKeys(const HEContext& cc,const fs::path& dir,const string& file) {
    cc->ClearEvalMultKeys();
    cc->ClearEvalAutomorphismKeys();
    malloc_trim(0);
    ifstream mult(dir/"mult-keys.bin",ios::binary);
    if(!mult || !cc->DeserializeEvalMultKey(mult,SerType::BINARY))
        throw runtime_error("loading relinearization keys for "+file);
    ifstream rotation(dir/("rotation_keys_"+file),ios::binary);
    if(!rotation || !cc->DeserializeEvalAutomorphismKey(rotation,SerType::BINARY))
        throw runtime_error("loading rotation keys for "+file);
}
// The counts below are native RNS coefficient payloads, excluding allocator metadata,
// context/precomputation tables, and shared object headers. RSS is reported separately.
uint64_t rnsBytes(const DCRTPoly& x) {
    return uint64_t(x.GetNumOfElements())*x.GetRingDimension()*sizeof(NativeInteger);
}
uint64_t cipherBytes(const Ctext& x) {
    uint64_t n=0; if(x)for(const auto& p:x->GetElements())n+=rnsBytes(p); return n;
}
void describeKeys(HEController& he,HEContext cc,const fs::path& dir,const fs::path& output) {
    ofstream f(output);
    f<<"layer,indices,boot_indices,rot_indices,shared_indices,boot_payload_B,rot_payload_B,shared_payload_B,unique_payload_B,serialized_B,rss_before_KiB,rss_loaded_KiB\n";
    const vector<vector<int>> rotations={{-1024,-32,-1,1,32,1024},
        {-4096,-1024,-256,-32,-16,-1,1,2,4,8,16,32,48,256,768,1024,-8192},
        {-2048,-256,-64,-16,-8,-1,1,2,4,8,16,24,64,192,256,-8192,8192,4096,-4096},{}};
    auto bs=cc->GetScheme()->EvalBootstrapKeyMapIndices(cc,slots);
    set<uint32_t> boot(bs.begin(),bs.end());
    for(int s=0;s<4;++s){
        string file=s==3?"fc_layer.bin":"layer"+to_string(s+1)+".bin";
        auto before=rssKiB(); loadLayerKeys(cc,dir,file);auto resident=rssKiB();
        const auto& keys=cc->GetEvalAutomorphismKeyMap(he.getPublicKey()->GetKeyTag());
        set<uint32_t> required;
        for(int step:rotations[s])required.insert(FindAutomorphismIndex2nComplex(step,cc->GetCyclotomicOrder()));
        uint64_t bb=0,rb=0,shared=0,all=0;int bc=0,rc=0,both=0;
        for(const auto& [idx,key]:keys) {
            uint64_t bytes=0;for(const auto& p:key->GetAVector())bytes+=rnsBytes(p);
            for(const auto& p:key->GetBVector())bytes+=rnsBytes(p);
            bool b=s<3 && boot.count(idx),r=s==3||required.count(idx);
            if(!b&&!r)throw runtime_error("unexpected evaluation key index");
            if(b){bb+=bytes;++bc;}if(r){rb+=bytes;++rc;}if(b&&r){shared+=bytes;++both;}
            all+=bytes;
        }
        f<<file<<','<<keys.size()<<','<<bc<<','<<rc<<','<<both<<','<<bb<<','<<rb<<','<<shared<<','<<all<<','
         <<fs::file_size(dir/("rotation_keys_"+file))<<','<<before<<','<<resident<<'\n';
    }
}

