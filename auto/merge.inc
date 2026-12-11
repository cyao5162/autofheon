// OpenFHE rotates left for positive indices. Compact left, then place each group right.
    template<class Rotate>
    Ctext compactMerge(const vector<Ctext>& input, SlotLayout old, int stride, int valid, Rotate rot) {
        if(input.size()<2 || old.count<1 || old.stride<1 || old.count>slots/old.stride ||
           valid<1 || valid>stride || stride>old.stride || input.size()>size_t(slots/stride/old.count))
            throw logic_error("invalid compact/merge capacity");
        auto start=Clock::now();
        vector<Ctext> groups;
        for(const auto& x:input) {
            Ctext compact;
            for(int j=0;j<old.count;++j) {
                int from=j*old.stride;
                auto pt=bank.get("extract_"+to_string(from)+"_"+to_string(valid),
                                 {1,slots},x->GetLevel(),[=]{
                    Values m(slots);
                    fill_n(m.begin()+from,valid,1.);
                    return m;
                });
                auto lane=rot(cc->EvalMult(x,pt),from-j*stride);
                compact=compact?cc->EvalAdd(compact,lane):lane;
            }
            groups.push_back(compact);
        }
        event(old.count==1?"isolate":"compact","before_join",start,valid);
        start=Clock::now();
        for(size_t i=1;i<groups.size();++i)
            groups[i]=rot(groups[i],-static_cast<int>(i)*old.count*stride);
        // Pairwise summation preserves the final unpaired group for odd fan-in.
        for(size_t gap=1;gap<groups.size();gap*=2)
            for(size_t i=0;i+gap<groups.size();i+=2*gap)
                groups[i]=cc->EvalAdd(groups[i],groups[i+gap]);
        lanes={static_cast<int>(input.size())*old.count,stride};
        event("merge","join",start,valid);
        return groups.front();
    }
    Ctext pack(Ctext a,Ctext b,int oldCount,int stride) {
        if(oldCount!=lanes.count)throw logic_error("unexpected input layout");
        return compactMerge({a,b},lanes,stride,stride,[&](Ctext x,int n){return rotate(x,n);});
    }

