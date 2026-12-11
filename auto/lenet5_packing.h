#pragma once

// Eq. (3-5). The first extraction also clears unused slots left by CKKS operators.
template<class Extract, class Rotate, class Add>
auto compactLanes(int count,int oldStride,int newStride,int valid,
                  Extract extract,Rotate rotate,Add add) {
    auto result=extract(0,valid);
    for(int j=1;j<count;++j) {
        auto part=extract(j*oldStride,valid);
        result=add(result,rotate(part,j*(oldStride-newStride)));
    }
    return result;
}

// Eq. (3-6), for already compacted and support-clean operands from the same boundary.
template<class Value,class Rotate,class Add>
auto mergeLanes(const Value& a,const Value& b,int oldCount,int newStride,Rotate rotate,Add add) {
    return add(a,rotate(b,-oldCount*newStride));
}
