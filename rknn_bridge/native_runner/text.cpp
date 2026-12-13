// RKLLM 1.3.1 runtime statistics. This is separate from the PC accuracy gate.
#include "common.hpp"
#include <rkllm.h>
#include <cstdio>
#include <regex>

struct Statistics {
    bool failed = false, finished = false;
    RKLLMPerfStat perf{};
};

int collect(RKLLMResult* result, void* userdata, LLMCallState state) {
    auto& stats = *static_cast<Statistics*>(userdata);
    if (state == RKLLM_RUN_ERROR) stats.failed = true;
    if (result && state == RKLLM_RUN_FINISH) {
        stats.finished = true;
        stats.perf = result->perf;
    }
    return 0;
}

static void check_driver() {
    using namespace bridge;
    std::ifstream version("/sys/module/rknpu/version");
    std::string raw;
    require(version >> raw && std::regex_match(raw, std::regex("[0-9]{1,5}(\\.[0-9]{1,5}){2}")),
            "cannot confirm the RKNPU driver version");
    unsigned major = 0, minor = 0, revision = 0;
    require(std::sscanf(raw.c_str(), "%u.%u.%u", &major, &minor, &revision) == 3 &&
            (major > 0 || minor > 9 || (minor == 9 && revision >= 7)),
            "RKLLM 1.3.1 driver check failed, need RKNPU >= 0.9.7, found " + raw);
}

static int check_package(const bridge::fs::path& root) {
    using namespace bridge;
    const auto stamp = read_json(local(root, "stamp.json"));
    require(stamp["kind"] == "rkllm_package" && stamp["schema_version"] == 1 &&
            stamp["status"] == "pc_accepted" && stamp["version"] == "1.3.1" &&
            stamp["driver_min"] == "0.9.7" && stamp["trial"].isString(), "missing PC acceptance stamp");
    for (auto file : {"rkllm.json", "plan.json", "recipe.json", "model.rkllm",
                      "text.cpp", "common.hpp", "CMakeLists.txt"}) {
        const auto path = local(root, file);
        require(fs::is_regular_file(path) && fs::file_size(path) &&
                stamp["files"][file] == sha256(path), "RKLLM package fingerprint mismatch");
    }
    const auto report = read_json(local(root, "rkllm.json"));
    const auto plan = read_json(local(root, "plan.json"));
    const auto recipe = read_json(local(root, "recipe.json"));
    require(report["kind"] == "rkllm" && report["version"] == stamp["version"] &&
            report["recommendation"] == "accepted" && report["trials"].isArray() &&
            recipe["target"] == stamp["target"], "inconsistent RKLLM package");
    for (auto field : {"kind", "version", "model_sha256", "reference_sha256", "datasets",
                       "limits", "requested_rates", "budget", "backend"}) {
        require(plan.isMember(field) && report[field] == plan[field], "RKLLM plan mismatch");
    }
    auto base = recipe;
    base.removeMember("hybrid_rate");
    require(plan["recipe"] == base && recipe["max_context"].isInt() && recipe["max_context"].asInt() >= 2,
            "invalid RKLLM recipe");
    bool found = false;
    for (const auto& t : report["trials"]) {
        if (t["id"] != stamp["trial"]) continue;
        require(!found && t["passed"] == true && t["recipe"] == recipe &&
                t["artifact_sha256"] == stamp["files"]["model.rkllm"], "unaccepted RKLLM trial");
        double nll = 0, matches = 0, count = 0;
        require(t["scores"].isArray() && t["scores"].size() == report["datasets"]["holdout"]["samples"].asUInt(),
                "incomplete RKLLM scores");
        for (const auto& s : t["scores"]) {
            require(s["tokens"].isUInt() && s["tokens"].asUInt() && s["matches"].isUInt() &&
                    s["matches"].asUInt() <= s["tokens"].asUInt() &&
                    s["quantized_nll"].isNumeric() && s["quantized_nll"].asDouble() >= 0, "invalid token count");
            matches += s["matches"].asDouble();
            count += s["tokens"].asDouble();
            nll += s["quantized_nll"].asDouble();
        }
        const auto& limits = plan["limits"];
        require(count > 0 && limits["min_token_agreement"].isNumeric() && limits["max_perplexity"].isNumeric() &&
                matches / count >= limits["min_token_agreement"].asDouble() &&
                std::exp(nll / count) <= limits["max_perplexity"].asDouble(), "RKLLM holdout gate failed");
        found = true;
    }
    require(found, "unknown RKLLM trial");
    return recipe["max_context"].asInt();
}

int main(int argc, char** argv) try {
    using namespace bridge;
    if (argc == 2 && std::string(argv[1]) == "--check-driver") {
        check_driver();
        std::cout << "RKNPU driver version check passed\n";
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "check") {
        check_package(argv[2]);
        std::cout << "PC acceptance and package fingerprints verified; no inference performed\n";
        return 0;
    }
    require(argc == 4, "usage: bridge-text PACKAGE_OR_MODEL RESULT.json PROMPT | check PACKAGE | --check-driver");
    require(!fs::exists(argv[2]), "result path already exists");
    check_driver();
    const bool packaged = fs::is_directory(argv[1]);
    const auto context = packaged ? check_package(argv[1]) : 512;
    const auto path = packaged ? local(argv[1], "model.rkllm").string() : std::string(argv[1]);
    auto hash = sha256(path);
    Statistics stats;
    LLMHandle handle{};
    RKLLMParam params = rkllm_createDefaultParam();
    params.model_path = path.c_str();
    params.max_context_len = context;
    params.max_new_tokens = 64;
    params.top_k = 1;
    params.is_async = false;
    RKLLMCallback callbacks{};
    callbacks.result_callback = collect;
    callbacks.result_userdata = &stats;
    require(rkllm_init(&handle, &params, &callbacks) == 0, "rkllm_init failed");
    RKLLMInput input{};
    input.input_type = RKLLM_INPUT_PROMPT;
    input.prompt_input = argv[3];
    input.role = "user";
    RKLLMInferParam infer{};
    infer.mode = RKLLM_INFER_GENERATE;
    const int rc = rkllm_run(handle, &input, &infer, &stats);
    rkllm_destroy(handle);
    auto& p = stats.perf;
    require(rc == 0 && stats.finished && !stats.failed && p.generate_tokens > 0 &&
            std::isfinite(p.generate_time_ms) && p.generate_time_ms > 0, "no generation statistics");
    JsonValue report;
    report["kind"] = "rkllm_runtime";
    report["schema_version"] = 1;
    report["artifact_sha256"] = hash;
    report["source"] = "RKLLMPerfStat";
    report["prefill_ms"] = p.prefill_time_ms;
    report["prefill_tokens"] = p.prefill_tokens;
    report["generate_ms"] = p.generate_time_ms;
    report["generate_tokens"] = p.generate_tokens;
    if (p.memory_usage_mb > 0 && std::isfinite(p.memory_usage_mb))
        report["vmhwm_mb"] = p.memory_usage_mb;
    save(argv[2], report);
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
