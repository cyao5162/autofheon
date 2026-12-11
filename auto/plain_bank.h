#pragma once
#include "fheon/core/HEController.h"
#include "utils/serial.h"
#include "cereal/archives/binary.hpp"
#include <filesystem>
#include <fstream>
#include <map>
#include <functional>

namespace experiment {
using namespace fheon;
using namespace lbcrypto;
namespace fs = std::filesystem;
using Values = std::vector<double>;
constexpr int slots = 16384;

struct SlotLayout {
    int count = 1;
    int stride = slots;
    Values repeat(const Values& base) const {
        if (count < 1 || stride < 1 || count * stride > slots || base.size() > size_t(stride))
            throw std::runtime_error("plaintext does not fit its sample lane");
        Values out(slots, 0.);
        for (int j = 0; j < count; ++j)
            std::copy(base.begin(), base.end(), out.begin() + j * stride);
        return out;
    }
    std::string id() const { return std::to_string(count) + "x" + std::to_string(stride); }
};

// Small, frequently reused masks stay resident. The much larger NTT-encoded convolution
// weights are streamed per output channel. Reading a polynomial does not call CKKS Encode.
class PlainBank {
public:
    HEContext cc;
    fs::path dir;
    bool preparing = true;
    uint64_t encodes = 0, diskBytes = 0;
    double readSeconds = 0;
    std::map<std::string,Ptext> resident;
    std::set<std::string> preparedLayers;
    PlainBank(HEContext c, fs::path d):cc(c),dir(d) { fs::create_directories(dir); }
    Ptext encode(const Values& values, int level) {
        if (!preparing) throw std::logic_error("online CKKS encoding of static plaintext");
        ++encodes;
        return cc->MakeCKKSPackedPlaintext(values,1,level,nullptr,slots);
    }
    Ptext get(const std::string& name, SlotLayout layout, int level, const std::function<Values()>& make) {
        std::string id = name+"_"+layout.id()+"_L"+std::to_string(level);
        auto it=resident.find(id);
        if(it!=resident.end()) return it->second;
        if(!preparing) throw std::logic_error("missing offline plaintext: "+id);
        auto p=encode(layout.repeat(make()),level);
        resident.emplace(id,p);
        return p;
    }
    static std::string layerId(const std::string& layer, SlotLayout layout, int level) {
        return layer+"_"+layout.id()+"_L"+std::to_string(level);
    }
    void save(const std::string& layer,int channel,const std::vector<Ptext>& pts) {
        if(!preparing) throw std::logic_error("online weight preparation");
        auto file=dir/(layer+"_"+std::to_string(channel)+".bin");
        std::ofstream out(file,std::ios::binary|std::ios::trunc);
        if(!out) throw std::runtime_error("cannot open "+file.string());
        cereal::BinaryOutputArchive archive(out);
        for(auto& p:pts) archive(p->GetScalingFactor(),uint64_t(p->GetNoiseScaleDeg()),uint64_t(p->GetLevel()),p->GetElement<DCRTPoly>());
        out.close();
        if(!out) throw std::runtime_error("writing "+file.string());
        diskBytes+=fs::file_size(file);
    }
    std::vector<Ptext> read(const std::string& layer,int channel,int count,int level) {
        auto begin=std::chrono::steady_clock::now();
        std::ifstream in(dir/(layer+"_"+std::to_string(channel)+".bin"),std::ios::binary);
        if(!in) throw std::runtime_error("missing encoded layer "+layer);
        cereal::BinaryInputArchive archive(in);
        std::vector<Ptext> pts;
        for(int i=0;i<count;++i) {
            DCRTPoly poly; double sf; uint64_t degree, encodedLevel;
            archive(sf,degree,encodedLevel,poly);
            if(encodedLevel!=size_t(level))throw std::runtime_error("cached weight level mismatch");
            auto pt=std::make_shared<CKKSPackedEncoding>(poly.GetParams(),cc->GetEncodingParams(),
                   std::vector<std::complex<double>>{},degree,encodedLevel,sf,slots);
            pt->GetElement<DCRTPoly>()=std::move(poly);
            pts.push_back(std::move(pt));
        }
        readSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        return pts;
    }
};
}
