    // Independent dot products share the same rotations. Only the start of each
    // 8x8 channel block survives GAP. Reductions may produce garbage in other slots;
    // the lane-start mask removes it before placing the ten class scores.
    Ctext packedHead(Ctext x,SlotLayout layout) {
        if(layout.stride < 4096 || layout.count * layout.stride > slots) throw logic_error("packed head capacity");
        keys("fc_layer.bin");lanes=layout;stage="tail";
        auto t=Clock::now();
        for(int shift=1;shift<64;shift*=2) x=cc->EvalAdd(x,rotate(x,shift));
        auto avg=mask("packed_gap",x->GetLevel(),4096,[](int i){return i%64==0?1./64:0.;});
        x=cc->EvalMult(x,avg);
        event("gap","packed_gap",t,64);
        t=Clock::now();Ctext scores;
        for(int j=9;j>=0;--j) {
            auto w=bank.get("packed_fc_row"+to_string(j),lanes,x->GetLevel(),[&]{
                auto row=load_fc_weights(weights+"layer_fc_weight.csv",10,64).at(j);
                Values data(4096);
                for(int ch=0;ch<64;++ch)data[64*ch]=row[ch];
                return data;
            });
            auto y=cc->EvalMult(x,w);
            for(int shift=64;shift<4096;shift*=2)y=cc->EvalAdd(y,rotate(y,shift));
            y=cc->EvalMult(y,first(1,y->GetLevel()));
            scores=scores?cc->EvalAdd(rotate(scores,-1),y):y;
        }
        auto biasValue=bias("layer_fc",1,scores->GetLevel());
        scores=cc->EvalAdd(scores,biasValue);
        event("fc","packed_fc",t,10);
        return scores;
    }

