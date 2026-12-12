// RKLLM 1.3.1 runtime statistics. This is separate from the PC accuracy gate.
#include "common.hpp"
#include <rkllm.h>
#include <cstdio>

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

int main(int argc, char** argv) try {
    using namespace bridge;
    require(argc == 4, "usage: bridge-text MODEL.rkllm RESULT.json PROMPT");
    require(!fs::exists(argv[2]), "result path already exists");
    std::ifstream version("/sys/module/rknpu/version");
    std::string raw;
    unsigned major = 0, minor = 0, revision = 0;
    if (version >> raw && std::sscanf(raw.c_str(), "%u.%u.%u", &major, &minor, &revision) == 3) {
        require(major > 0 || minor > 9 || (minor == 9 && revision >= 7),
                "RKLLM 1.3.1 driver check failed, need RKNPU >= 0.9.7, found " + raw);
    }
    auto hash = sha256(argv[1]);
    Statistics stats;
    LLMHandle handle{};
    RKLLMParam params = rkllm_createDefaultParam();
    params.model_path = argv[1];
    params.max_context_len = 512;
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
