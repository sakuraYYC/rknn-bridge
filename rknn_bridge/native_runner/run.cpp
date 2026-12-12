#include "tail.hpp"
#include <condition_variable>
#include <mutex>
#include <set>
#include <thread>

namespace bridge {
bool equivalent(const JsonValue& a, const JsonValue& b) {
    if (a.isNumeric() && b.isNumeric()) return a.asDouble() == b.asDouble();
    if (a.type() != b.type() || a.size() != b.size()) return false;
    if (a.isObject()) {
        for (auto k : a.getMemberNames()) if (!b.isMember(k) || !equivalent(a[k], b[k])) return false;
        return true;
    }
    if (a.isArray()) {
        for (unsigned i = 0; i < a.size(); ++i) if (!equivalent(a[i], b[i])) return false;
        return true;
    }
    return a == b;
}

void verify_device(const fs::path& dir, const JsonValue& study, const JsonValue& contract,
                   const std::set<unsigned>& ids) {
    const auto path = local(dir, "board-check.json");
    if (!fs::exists(path)) return;
    const auto check = read_json(path);
    const auto& confirmed = study["confirmation"];
    const auto& outputs = check["outputs"];
    const auto& limits = study["limits"]["rmse"];
    const auto& reference = contract.isMember("partition")
        ? contract["partition"]["original_sha256"] : study["model_sha256"];
    const bool classification = confirmed.isMember("classification") && !confirmed["classification"].isNull();
    require(check["kind"] == "board_check" && check["schema_version"] == 1 && check["passed"] == true &&
            check["stamp_sha256"] == sha256(dir / "stamp.json") &&
            check["artifact_sha256"] == study["artifact_sha256"] &&
            (check["reference_sha256"] == reference ||
             (study.isMember("patch_sha256") &&
              check["reference_sha256"] == read_json(dir / "patch.json")["original_sha256"])) &&
            check["full_holdout"] == (ids.size() == study["splits"]["holdout"]["rows"].asUInt()) &&
            check.get("classification", classification) == classification &&
            check["samples"].isArray() && check["samples"].size() == ids.size(),
            "device check mismatch or failure");
    for (unsigned i = 0; i < ids.size(); ++i)
        require(check["samples"][i] == contract["samples"][i]["sample"], "device check row mismatch");
    for (auto key : {"new_errors", "class_disagreements"}) {
        std::set<unsigned> seen;
        require(check[key].isArray() && (classification || check[key].empty()), "invalid class comparison");
        for (const auto& row : check[key])
            require(row.isUInt() && ids.count(row.asUInt()) && seen.insert(row.asUInt()).second,
                    "invalid device classification sample");
    }
    require(check["new_errors"].size() <= study.get("max_new_errors", 0).asUInt() &&
            outputs.isObject() && outputs.getMemberNames() == confirmed["holdout"].getMemberNames(),
            "device error count or output mismatch");
    for (const auto& key : outputs.getMemberNames()) {
        const auto& error = outputs[key]["rmse"];
        require(outputs[key]["name"] == key && error.isNumeric() && std::isfinite(error.asDouble()) &&
                error.asDouble() >= 0 && (!limits.isMember(key) || error.asDouble() <= limits[key].asDouble()),
                "device RMSE outside acceptance limits");
    }
}

JsonValue verify(const fs::path& dir) {
    require(!fs::is_symlink(dir) && !fs::exists(local(dir, "field-block.json")), "invalid or blocked package");
    require(!fs::exists(local(dir, "board-block.json")), "device validation failed");
    auto stamp = read_json(local(dir, "stamp.json"));
    auto& files = stamp["files"];
    require(stamp["schema_version"] == 1 && stamp["kind"] == "ship" &&
            stamp["status"] == "confirmed" && files.isObject(),
            "unaccepted package");
    for (auto name : {"acceptance.json", "study.json", "holdout.json", "validation.json", "compiler.json",
                      "contract.json", "recommended.json", "recommended.rknn", "readback.json", "labels.json",
                      "common.hpp", "tail.hpp", "npu.hpp", "run.cpp", "CMakeLists.txt"})
        require(files.isMember(name), "incomplete package");
    for (const auto& key : files.getMemberNames())
        require(sha256(local(dir, key)) == files[key].asString(), "digest mismatch for " + key);
    auto receipt = read_json(dir / "acceptance.json");
    require(receipt["kind"] == "acceptance" && receipt["status"] == "confirmed" &&
            files["holdout.json"] == stamp["report_sha256"], "invalid acceptance report");
    for (auto name : {"study.json", "holdout.json", "validation.json", "compiler.json",
                      "recommended.json", "recommended.rknn"})
        require(receipt["files"][name] == files[name], "acceptance hash mismatch");
    auto study = read_json(dir / "study.json");
    if (study.isMember("patch_sha256"))
        require(files.isMember("patch.json") && files["patch.json"] == study["patch_sha256"] &&
                receipt["files"]["patch.json"] == files["patch.json"], "unverified graph patch");
    require(study["decision"]["status"] == "confirmed" && study["artifact_sha256"] == files["recommended.rknn"]
            && study["decision"]["recommended"] == receipt["selected"] && receipt["selected"] == stamp["selected"]
            && stamp["target"] == study["target"], "study did not confirm artifact");
    auto contract = read_json(dir / "contract.json");
    auto compiler = read_json(dir / "compiler.json");
    for (const auto& key : compiler.getMemberNames())
        require(equivalent(contract[key], compiler[key]), "preprocessing contract differs from compiler");
    require(contract["model"] == "recommended.rknn" && contract["normalization"] == "compiled" &&
            contract.isMember("tail") == compiler.isMember("partition") && contract["inputs"].isArray() &&
            !contract["inputs"].empty() && contract["samples"].isArray() && !contract["samples"].empty(),
            "unknown preprocessing");
    std::set<unsigned> seen;
    for (const auto& row : contract["samples"]) {
        const auto index = row["sample"].asUInt();
        require(index && index <= study["splits"]["holdout"]["rows"].asUInt() && seen.insert(index).second
                && row["inputs"].size() == contract["inputs"].size(), "invalid holdout sample");
        unsigned port = 0;
        for (const auto& input : row["inputs"]) {
            auto filename = "s" + std::to_string(index) + "-i" + std::to_string(port++) + ".bin";
            require(input["file"] == filename && files.isMember(filename) && input["sha256"] == files[filename],
                    "unsealed sample input");
        }
    }
    verify_device(dir, study, contract, seen);
    if (contract.isMember("tail")) {
        require(files.isMember("tail.onnx") && files.isMember("split.json"), "missing CPU tail");
        auto split = read_json(dir / "split.json");
        require(split["passed"] == true && split["tail_sha256"] == files["tail.onnx"] &&
                compiler["partition"]["tail_sha256"] == files["tail.onnx"] &&
                equivalent(compiler["partition"]["cut"], contract["tail"]) &&
                equivalent(split["cut"], contract["tail"]), "CPU tail failed acceptance");
    }
    return contract;
}

bool valid_mask(unsigned m) { return m == 1 || m == 2 || m == 4 || m == 3 || m == 7; }

struct Job {
    JsonValue contract, info;
    Npu npu;
    std::unique_ptr<Tail> tail;
    std::vector<Tensors> samples;
    unsigned mask;
    double budget;

    Job(const fs::path& dir, unsigned mask, double budget, const fs::path& batch = {})
        : contract(verify(dir)), npu(dir / "recommended.rknn", mask), mask(mask), budget(budget) {
        auto observed = npu.inspect(dir / "recommended.rknn");
        auto readback = read_json(dir / "readback.json");
        require(readback["passed"] == true && readback["artifact_sha256"] == observed["artifact_sha256"],
                "failed hardware audit");
        require(readback["runtime"]["api"] == observed["api"] &&
                readback["runtime"]["driver"] == observed["driver"],
                "runtime version changed since device audit");
        for (auto key : {"inputs", "outputs"})
            require(equivalent(readback["runtime"][key], observed[key]), "runtime port mismatch");
        info["artifact_sha256"] = observed["artifact_sha256"];
        info["stamp_sha256"] = sha256(dir / "stamp.json");
        info["mask"] = mask;
        info["budget_ms"] = budget;
        if (contract.isMember("tail")) tail = std::make_unique<Tail>(dir, contract["tail"]);
        if (!batch.empty()) {
            const auto incoming = read_json(batch);
            require(incoming["kind"] == "live_inputs" && incoming["schema_version"] == 1 &&
                    incoming["stamp_sha256"] == info["stamp_sha256"] &&
                    incoming["samples"].isArray() && !incoming["samples"].empty() &&
                    incoming["samples"].size() <= 1024, "input batch belongs to a different package");
            info["batch_sha256"] = sha256(batch);
            contract["samples"] = incoming["samples"];
        }
        for (const auto& sample : contract["samples"])
            samples.push_back(load_sample(batch.empty() ? dir : batch.parent_path(), contract["inputs"], sample));
    }

    JsonValue run(unsigned index, Clock::time_point requested, bool scores, size_t* remaining = nullptr) {
        auto started = Clock::now();
        auto output = npu.run(samples.at(index), contract["inputs"]);
        auto transfer = Clock::now();
        if (tail) output = tail->run(output);
        auto finished = Clock::now();
        JsonValue result;
        result["sample"] = contract["samples"][index]["sample"];
        result["queue_ms"] = elapsed(requested, started);
        result["npu_ms"] = elapsed(started, transfer);
        if (tail) result["cpu_ms"] = elapsed(transfer, finished);
        result["run_ms"] = elapsed(started, finished);
        result["total_ms"] = elapsed(requested, finished);
        if (budget) result["timeout"] = elapsed(requested, finished) > budget;
        if (scores) result["outputs"] = predictions(output, remaining);
        return result;
    }
};

struct Admission {
    std::mutex lock;
    std::condition_variable signal;
    size_t ready = 0;
    bool released = false;
    std::vector<unsigned> masks;
    Clock::time_point start;
};

using Jobs = std::vector<std::unique_ptr<Job>>;

// All threads are ready before dispatch. A conflicting request cannot overtake
// an earlier entry. Disjoint masks can execute together.
JsonValue dispatch(Jobs& jobs, bool scores) {
    Admission state;
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> failures(jobs.size());
    std::vector<JsonValue> rows(jobs.size());
    for (auto& job : jobs) state.masks.push_back(job->mask);
    auto release = [&] {
        state.start = Clock::now();
        state.released = true;
        state.signal.notify_all();
    };
    try {
        for (size_t i = 0; i < jobs.size(); ++i) workers.emplace_back([&, i] {
            std::unique_lock<std::mutex> lock(state.lock);
            ++state.ready;
            state.signal.notify_all();
            state.signal.wait(lock, [&] {
                if (!state.released) return false;
                for (size_t j = 0; j < i; ++j) if (state.masks[j] & jobs[i]->mask) return false;
                return true;
            });
            lock.unlock();
            try { rows[i] = jobs[i]->run(0, state.start, scores); }
            catch (...) { failures[i] = std::current_exception(); }
            lock.lock();
            state.masks[i] = 0;
            state.signal.notify_all();
        });
    } catch (...) {
        { std::lock_guard<std::mutex> lock(state.lock); release(); }
        for (auto& worker : workers) worker.join();
        throw;
    }
    {
        std::unique_lock<std::mutex> lock(state.lock);
        state.signal.wait(lock, [&] { return state.ready == jobs.size(); });
        release();
    }
    for (auto& worker : workers) worker.join();
    JsonValue round(Json::arrayValue);
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (failures[i]) std::rethrow_exception(failures[i]);
        round.append(rows[i]);
    }
    return round;
}

JsonValue schedule(const fs::path& path) {
    auto plan = read_json(path);
    Jobs jobs;
    JsonValue out;
    out["kind"] = "schedule_run";
    out["schema_version"] = 1;
    out["schedule_sha256"] = sha256(path);
    require(plan["schema_version"] == 1 && plan["target"] == "rk3588" && plan["kind"] == "schedule" &&
            plan["jobs"].isArray() && plan["jobs"].size() >= 2 && plan["jobs"].size() <= 16,
            "expected 2 to 16 RK3588 models");
    std::set<std::string> used;
    for (const auto& spec : plan["jobs"]) {
        auto dir = local(path.parent_path(), spec["package"].asString());
        require(used.insert(spec["package"].asString()).second, "duplicate package");
        unsigned m = spec["mask"].asUInt();
        auto budget = spec["budget_ms"].asDouble();
        require(spec["mask"].isUInt() && spec["order"].isUInt() && spec["budget_ms"].isNumeric() &&
                valid_mask(m) && budget > 0 && std::isfinite(budget) && spec["order"].asUInt() == jobs.size(),
                "invalid order, mask or budget");
        require(spec["stamp_sha256"].asString() == sha256(local(dir, "stamp.json")), "stamp changed");
        auto start = Clock::now();
        jobs.push_back(std::make_unique<Job>(dir, m, budget));
        require(jobs.back()->contract["target"] == plan["target"], "schedule chip mismatch");
        auto info = jobs.back()->info;
        info["load_ms"] = elapsed(start);
        info["package"] = spec["package"];
        out["jobs"].append(info);
    }
    unsigned count = plan["rounds"].asUInt();
    require(count >= 1 && count <= 1000, "invalid round count");
    for (unsigned i = 0; i < count; ++i) out["rounds"].append(dispatch(jobs, i == 0));
    return out;
}

// Single-context measurement. Cycle through the sealed samples evenly. File IO,
// model setup, JSON creation and the warm-up loop stay outside run_ms.
JsonValue profile(const fs::path& dir, const std::string& runner) {
    const auto check = local(dir, "board-check.json");
    require(fs::is_regular_file(check), "run board-check and use its verified package before profiling");
    const auto evidence = sha256(check);
    Job job(dir, 0, 0);
    require(!job.samples.empty() && job.samples.size() <= 1024, "invalid profile sample count");
    const auto expected = read_json(dir / "readback.json")["runtime"];
    const auto n = static_cast<unsigned>(job.samples.size());
    const auto warmup = ((32 + n - 1) / n) * n;
    const auto count = ((256 + n - 1) / n) * n;
    JsonValue out;
    out["kind"] = "board_profile";
    out["schema_version"] = 1;
    out["stamp_sha256"] = job.info["stamp_sha256"];
    out["artifact_sha256"] = job.info["artifact_sha256"];
    out["board_check_sha256"] = evidence;
    const auto validation = read_json(check);
    if (validation.isMember("runner_sha256")) {
        require(validation["runner_sha256"] == runner, "use the binary that performed the verified replay");
        out["runner_sha256"] = runner;
    }
    out["api"] = expected["api"];
    out["driver"] = expected["driver"];
    out["mask"] = 0;
    out["warmup"] = warmup;
    for (unsigned i = 0; i < warmup; ++i) job.run(i % n, Clock::now(), false);
    for (unsigned i = 0; i < count; ++i) {
        const auto row = job.run(i % n, Clock::now(), false);
        JsonValue duration;
        duration["sample"] = row["sample"];
        duration["run_ms"] = row["run_ms"];
        out["timings"].append(duration);
    }
    require(evidence == sha256(check) && job.info["stamp_sha256"] == sha256(dir / "stamp.json"),
            "package changed during measurement");
    return out;
}
} // namespace bridge

int main(int argc, char** argv) try {
    using namespace bridge;
    const bool live = argc > 1 && std::string(argv[1]) == "infer";
    require(argc == (live ? 5 : 4), "usage: bridge-runner run PACKAGE RESULT.json | "
            "infer PACKAGE INPUTS.json RESULT.json | schedule PLAN.json RESULT.json | bench PACKAGE RESULT.json");
    require(!fs::exists(argv[argc - 1]), "result path already exists");
    JsonValue out;
    if (std::string(argv[1]) == "schedule") out = schedule(argv[2]);
    else if (std::string(argv[1]) == "bench") out = profile(argv[2], sha256("/proc/self/exe"));
    else {
        require(live || std::string(argv[1]) == "run", "unknown command");
        const auto start = Clock::now();
        Job job(argv[2], 0, 0, live ? fs::path(argv[3]) : fs::path());
        out = job.info;
        out["kind"] = live ? "live_inference" : "board_replay";
        out["schema_version"] = 1;
        out["load_ms"] = elapsed(start);
        if (!live) out["runner_sha256"] = sha256("/proc/self/exe");
        size_t remaining = 32u * 1024 * 1024;
        for (unsigned i = 0; i < job.samples.size(); ++i)
            out["samples"].append(job.run(i, Clock::now(), true, live ? nullptr : &remaining));
    }
    save(argv[argc - 1], out);
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
