#pragma once
#include "npu.hpp"

#ifdef BRIDGE_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace bridge {
class Tail {
#ifdef BRIDGE_ORT
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "rknn-bridge"};
    Ort::Session session{nullptr};
    std::vector<int64_t> shape;
    std::string port;
    std::vector<std::string> names;
#endif
public:
    Tail(const fs::path& dir, const JsonValue& cut) {
#ifdef BRIDGE_ORT
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        session = Ort::Session(env, (dir / "tail.onnx").c_str(), options);
        Ort::AllocatorWithDefaultOptions alloc;
        require(session.GetInputCount() == 1, "expected one CPU input");
        port = session.GetInputNameAllocated(0, alloc).get();
        require(port == cut["tensor"].asString(), "partition name mismatch");
        auto info = session.GetInputTypeInfo(0);
        auto type = info.GetTensorTypeAndShapeInfo();
        shape = type.GetShape();
        require(type.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                shape.size() == cut["shape"].size(), "partition input type mismatch");
        for (unsigned i = 0; i < shape.size(); i++)
            require(shape[i] > 0 && shape[i] == cut["shape"][i].asInt64(), "partition shape mismatch");
        for (unsigned i = 0; i < session.GetOutputCount(); ++i)
            names.emplace_back(session.GetOutputNameAllocated(i, alloc).get());
#else
        (void)dir;
        (void)cut;
        throw std::runtime_error("CPU partition requires -DORT_ROOT=...");
#endif
    }

    Tensors run(Tensors& intermediate) {
#ifdef BRIDGE_ORT
        require(intermediate.size() == 1, "expected one NPU output");
        auto& v = intermediate[0];
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(mem, v.data(), v.size(), shape.data(), shape.size());
        require(input.GetTensorTypeAndShapeInfo().GetElementCount() == v.size(), "partition length mismatch");
        const char* input_name = port.c_str();
        std::vector<const char*> outputs;
        for (const auto& name : names) outputs.push_back(name.c_str());
        auto values = session.Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, outputs.data(), outputs.size());
        Tensors result;
        for (auto& value : values) {
            auto type = value.GetTensorTypeAndShapeInfo();
            require(type.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "expected CPU float output");
            auto first = value.GetTensorData<float>();
            result.emplace_back(first, first + type.GetElementCount());
            const auto& scores = result.back();
            require(std::all_of(scores.begin(), scores.end(), [](float f) { return std::isfinite(f); }),
                    "CPU output not finite");
        }
        return result;
#else
        (void)intermediate;
        throw std::runtime_error("CPU partition requires -DORT_ROOT=...");
#endif
    }
};
} // namespace bridge
