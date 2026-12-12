#pragma once

#include "common.hpp"
#include <rknn_api.h>
#include <cstdint>
#include <limits>

namespace bridge {
using Tensors = std::vector<std::vector<float>>;

inline void check(int status, const std::string& api) {
    require(status == RKNN_SUCC, api + " failed (" + std::to_string(status) + ")");
}

struct Context {
    rknn_context value{};
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    explicit Context(const fs::path& model) {
        auto s = model.string();
        check(rknn_init(&value, s.data(), 0, 0, nullptr), "rknn_init");
    }
    ~Context() { rknn_destroy(value); }
};

class Npu {
    Context ctx;
    std::vector<rknn_tensor_attr> inputs, outputs;

    std::vector<rknn_tensor_attr> query(rknn_query_cmd cmd, uint32_t count) const {
        require(count && count <= 1024, "unsupported port count");
        std::vector<rknn_tensor_attr> attrs(count);
        for (uint32_t i = 0; i < count; ++i) {
            attrs[i].index = i;
            check(rknn_query(ctx.value, cmd, &attrs[i], sizeof(attrs[i])), "query tensor");
            require(attrs[i].n_dims <= RKNN_MAX_DIMS, "invalid dimensions");
        }
        return attrs;
    }

    static JsonValue describe(const std::vector<rknn_tensor_attr>& attrs) {
        JsonValue result(Json::arrayValue);
        for (const auto& a : attrs) {
            JsonValue row;
            row["name"] = a.name;
            row["index"] = a.index;
            row["layout"] = get_format_string(a.fmt);
            row["dtype"] = get_type_string(a.type);
            row["quantization"] = get_qnt_type_string(a.qnt_type);
            row["shape"] = JsonValue(Json::arrayValue);
            for (uint32_t j = 0; j < a.n_dims; ++j) row["shape"].append(a.dims[j]);
            if (a.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) {
                row["scale"] = a.scale;
                row["zero_point"] = a.zp;
            }
            if (a.qnt_type == RKNN_TENSOR_QNT_DFP) row["fractional_length"] = a.fl;
            result.append(row);
        }
        return result;
    }

public:
    explicit Npu(const fs::path& path, unsigned mask = 0) : ctx(path) {
        if (mask) {
            require(mask <= 7, "invalid RK3588 mask");
            check(rknn_set_core_mask(ctx.value, static_cast<rknn_core_mask>(mask)), "set core mask");
        }
        rknn_input_output_num counts{};
        check(rknn_query(ctx.value, RKNN_QUERY_IN_OUT_NUM, &counts, sizeof(counts)), "query ports");
        inputs = query(RKNN_QUERY_INPUT_ATTR, counts.n_input);
        outputs = query(RKNN_QUERY_OUTPUT_ATTR, counts.n_output);
    }

    JsonValue inspect(const fs::path& path) const {
        rknn_sdk_version version{};
        check(rknn_query(ctx.value, RKNN_QUERY_SDK_VERSION, &version, sizeof(version)), "query version");
        JsonValue result;
        result["schema_version"] = 1;
        result["kind"] = "runtime";
        result["api"] = version.api_version;
        result["driver"] = version.drv_version;
        result["artifact_sha256"] = sha256(path);
        result["inputs"] = describe(inputs);
        result["outputs"] = describe(outputs);
        return result;
    }

    Tensors run(const Tensors& values, const JsonValue& ports) {
        require(values.size() == inputs.size() && ports.size() == inputs.size(), "input count mismatch");
        std::vector<rknn_input> feed(inputs.size());
        Tensors converted(inputs.size());
        for (unsigned i = 0; i < inputs.size(); ++i) {
            auto& p = ports[i];
            require(p["name"].asString() == inputs[i].name && p["transport"].asString() == "float32",
                    "input transport or port differs from contract");
            auto layout = p["layout"].asString();
            require(layout == "NCHW" || layout == "NHWC" || layout == "UNDEFINED", "layout mismatch");
            require(values[i].size() == inputs[i].n_elems, "input element count mismatch");
            feed[i].index = i;
            feed[i].type = RKNN_TENSOR_FLOAT32;
            auto& dims = p["shape"];
            require(dims.size() == inputs[i].n_dims, "runtime rank differs from contract");
            auto& a = inputs[i];
            auto& buf = converted[i];
            if (layout == "NCHW" && a.fmt == RKNN_TENSOR_NHWC && dims.size() == 4) {
                // RKNN 2.3.2 may log a normalization error but return success on NCHW.
                const size_t n = dims[0].asUInt(), c = dims[1].asUInt();
                const size_t h = dims[2].asUInt(), w = dims[3].asUInt();
                require(n == a.dims[0] && h == a.dims[1] && w == a.dims[2] && c == a.dims[3],
                        "runtime NHWC shape differs from contract");
                buf.resize(values[i].size());
                for (size_t b = 0; b < n; ++b)
                    for (size_t k = 0; k < c; ++k)
                        for (size_t s = 0; s < h * w; ++s)
                            buf[(b * h * w + s) * c + k] = values[i][(b * c + k) * h * w + s];
            } else {
                require(layout == get_format_string(a.fmt), "unsupported input layout conversion");
                for (unsigned j = 0; j < a.n_dims; ++j)
                    require(dims[j].asUInt() == a.dims[j], "runtime input shape mismatch");
                buf = values[i];
            }
            feed[i].fmt = a.fmt;
            feed[i].size = static_cast<uint32_t>(values[i].size() * sizeof(float));
            feed[i].buf = buf.data();
        }
        check(rknn_inputs_set(ctx.value, feed.size(), feed.data()), "rknn_inputs_set");
        check(rknn_run(ctx.value, nullptr), "rknn_run");
        std::vector<rknn_output> read(outputs.size());
        for (unsigned i = 0; i < read.size(); ++i) {
            read[i].index = i;
            read[i].want_float = 1;
        }
        check(rknn_outputs_get(ctx.value, read.size(), read.data(), nullptr), "rknn_outputs_get");
        Tensors result;
        try {
            for (unsigned i = 0; i < read.size(); ++i) {
                const auto* first = static_cast<float*>(read[i].buf);
                require(first && read[i].size == outputs[i].n_elems * sizeof(float), "invalid output size");
                result.emplace_back(first, first + outputs[i].n_elems);
                // Build one diagnostic per tensor, never a std::string per pixel.
                const auto& values = result.back();
                require(std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
                        "non-finite output");
            }
        } catch (...) {
            rknn_outputs_release(ctx.value, read.size(), read.data());
            throw;
        }
        check(rknn_outputs_release(ctx.value, read.size(), read.data()), "rknn_outputs_release");
        return result;
    }
};

inline Tensors load_sample(const fs::path& dir, const JsonValue& ports, const JsonValue& row) {
    require(ports.isArray() && row["inputs"].isArray() && row["inputs"].size() == ports.size(),
            "sample does not match input count");
    Tensors out;
    for (unsigned i = 0; i < ports.size(); ++i) {
        size_t n = 1;
        for (const auto& x : ports[i]["shape"]) {
            require(x.isUInt() && x.asUInt() && n <= (1u << 28) / x.asUInt(), "invalid input dimension");
            n *= x.asUInt();
        }
        const auto& desc = row["inputs"][i];
        auto path = local(dir, desc["file"].asString());
        require(sha256(path) == desc["sha256"].asString(), "sample digest mismatch");
        out.push_back(tensor(path, n));
    }
    return out;
}

// Full device verification needs every element, including spatial feature maps.
// Pack only board replays. Probes, live inference and schedule traces keep their
// compact summaries. The wire bytes are IEEE 754 float32, little-endian.
inline void pack_scores(JsonValue& item, const std::vector<float>& values, size_t& remaining) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "requires float32");
    const uint16_t one = 1;
    require(*reinterpret_cast<const unsigned char*>(&one) == 1, "packed scores require little endian");
    require(values.size() <= remaining / sizeof(float),
            "packed replay outputs exceed 32 MiB; ship fewer holdout samples");
    const auto bytes = static_cast<int>(values.size() * sizeof(float));
    remaining -= static_cast<size_t>(bytes);
    const auto* src = reinterpret_cast<const unsigned char*>(values.data());
    const auto length = 4 * ((bytes + 2) / 3);
    std::string output(static_cast<size_t>(length) + 1, '\0');
    require(EVP_EncodeBlock(reinterpret_cast<unsigned char*>(output.data()), src, bytes) == length,
            "unable to encode device output");
    output.resize(length);
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned n = 0;
    require(EVP_Digest(src, bytes, digest, &n, EVP_sha256(), nullptr) == 1 && n == 32,
            "unable to fingerprint device output");
    std::ostringstream hash;
    for (unsigned i = 0; i < n; ++i)
        hash << std::hex << std::setfill('0') << std::setw(2) << unsigned(digest[i]);
    item["f32le_sha256"] = hash.str();
    item["f32le_base64"] = output;
}

inline JsonValue predictions(const Tensors& output, size_t* remaining = nullptr) {
    JsonValue rows(Json::arrayValue);
    for (const auto& values : output) {
        require(!values.empty(), "empty output");
        JsonValue item;
        item["elements"] = Json::UInt64(values.size());
        item["argmax"] = Json::UInt64(std::max_element(values.begin(), values.end()) - values.begin());
        if (values.size() <= 1024) {
            for (float v : values) item["values"].append(v);
        } else if (remaining) {
            pack_scores(item, values, *remaining);
        }
        rows.append(item);
    }
    return rows;
}
} // namespace bridge
