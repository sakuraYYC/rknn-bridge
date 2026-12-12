#pragma once

#include <json/json.h>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bridge {
namespace fs = std::filesystem;
using JsonValue = Json::Value;
using Clock = std::chrono::steady_clock;

inline double elapsed(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

inline JsonValue read_json(const fs::path& path) {
    require(fs::is_regular_file(path) && fs::file_size(path) <= 64 * 1024 * 1024,
            "missing or oversized JSON document");
    std::ifstream file(path, std::ios::binary);
    Json::CharReaderBuilder reader;
    reader["collectComments"] = false;
    reader["allowComments"] = false;
    reader["rejectDupKeys"] = true;
    reader["failIfExtra"] = true;
    JsonValue obj;
    std::string errors;
    require(file && Json::parseFromStream(reader, file, &obj, &errors) && obj.isObject(),
            "invalid JSON document");
    return obj;
}

inline void save(const fs::path& path, const JsonValue& obj) {
    std::ostringstream data;
    data << obj << '\n';
    auto contents = data.str();
    // Exclusive creation also protects results when two invocations race.
    auto file = std::fopen(path.c_str(), "wbx");
    require(file != nullptr, "cannot create new result file");
    const auto written = std::fwrite(contents.data(), 1, contents.size(), file);
    const auto closed = std::fclose(file);
    require(written == contents.size() && closed == 0, "failed to save result");
}

inline std::string sha256(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(f && ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr), "cannot hash file");
    std::array<char, 65536> buffer;
    while (f.read(buffer.data(), buffer.size()) || f.gcount()) {
        require(EVP_DigestUpdate(ctx.get(), buffer.data(), f.gcount()), "digest failed");
    }
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned length = 0;
    require(f.eof() && EVP_DigestFinal_ex(ctx.get(), bytes, &length), "incomplete digest");
    std::ostringstream oss;
    for (unsigned i = 0; i < length; i++)
        oss << std::hex << std::setfill('0') << std::setw(2) << unsigned(bytes[i]);
    return oss.str();
}

inline fs::path local(const fs::path& root, const std::string& name) {
    require(!name.empty() && name != "." && name != ".." &&
            name.find_first_of("/\\:") == std::string::npos && name.find('\0') == std::string::npos,
            "expected a single local filename");
    auto file = root / name;
    require(!fs::is_symlink(file), "symbolic links are not supported");
    return file;
}

inline std::vector<float> tensor(const fs::path& path, size_t elements) {
    require(elements && elements <= (1u << 28) && fs::is_regular_file(path) &&
            fs::file_size(path) == elements * sizeof(float), "tensor size mismatch");
    std::vector<float> values(elements);
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(float));
    require(input && std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
            "invalid float32 tensor");
    return values;
}
} // namespace bridge
