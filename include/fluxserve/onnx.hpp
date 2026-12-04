#pragma once
#include "batcher.hpp"
#include <onnxruntime_cxx_api.h>
#include <string>
#include <memory>
#include <cstdint>
namespace fluxserve {
// One float32 input/output, rank 2, dynamic batch and fixed feature widths.
class OnnxModel {
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"fluxserve"};
    Ort::SessionOptions options_;
    Ort::Session session_;
    std::string input_,output_;
    std::size_t in_,out_;
public:
    explicit OnnxModel(const char* path):session_(env_,path,options_) {
        if(session_.GetInputCount()!=1||session_.GetOutputCount()!=1)
            throw std::invalid_argument("expected one input and output");
        Ort::AllocatorWithDefaultOptions allocator;
        input_=session_.GetInputNameAllocated(0,allocator).get();
        output_=session_.GetOutputNameAllocated(0,allocator).get();
        auto it=session_.GetInputTypeInfo(0),ot=session_.GetOutputTypeInfo(0);
        auto i=it.GetTensorTypeAndShapeInfo(),o=ot.GetTensorTypeAndShapeInfo();
        auto a=i.GetShape(),b=o.GetShape();
        if(a.size()!=2||b.size()!=2||a[0]>=0||b[0]>=0||a[1]<=0||b[1]<=0||
           i.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||
           o.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::invalid_argument("expected dynamic batch rank-2 float tensors");
        in_=a[1]; out_=b[1];
    }
    Batch operator()(const Batch& batch) {
        if(batch.empty()) return {};
        Tensor flat;
        for(const auto& x:batch) {
            if(x.size()!=in_) throw std::invalid_argument("wrong input width");
            flat.insert(flat.end(),x.begin(),x.end());
        }
        int64_t shape[]={static_cast<int64_t>(batch.size()),static_cast<int64_t>(in_)};
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto tensor=Ort::Value::CreateTensor<float>(mem,flat.data(),flat.size(),shape,2);
        const char* in=input_.c_str(); const char* out=output_.c_str();
        auto y=session_.Run(Ort::RunOptions{nullptr},&in,&tensor,1,&out,1);
        auto dims=y[0].GetTensorTypeAndShapeInfo().GetShape();
        if(dims!=std::vector<int64_t>{static_cast<int64_t>(batch.size()),static_cast<int64_t>(out_)})
            throw std::runtime_error("unexpected output shape");
        const float* ptr=y[0].GetTensorData<float>();
        Batch result;
        for(std::size_t j=0;j<batch.size();++j) result.emplace_back(ptr+j*out_,ptr+(j+1)*out_);
        return result;
    }
};
}
