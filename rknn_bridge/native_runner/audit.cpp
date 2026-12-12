// Diagnostic only. No acceptance status is created by this tool.
#include "npu.hpp"

int main(int argc, char** argv) try {
    using namespace bridge;
    require(argc == 3 || argc == 4, "usage: bridge-audit MODEL.rknn RESULT.json [PROBE.json]");
    require(!fs::exists(argv[2]), "result path already exists");
    fs::path model(argv[1]);
    Npu npu(model);
    auto report = npu.inspect(model);
    if (argc == 4) {
        fs::path plan(argv[3]);
        auto probe = read_json(plan);
        require(probe["samples"].isArray() && !probe["samples"].empty(), "empty probe");
        report["probe_sha256"] = sha256(plan);
        for (const auto& sample : probe["samples"]) {
            auto values = load_sample(plan.parent_path(), probe["inputs"], sample);
            JsonValue row;
            row["sample"] = sample["sample"];
            row["outputs"] = predictions(npu.run(values, probe["inputs"]));
            report["samples"].append(row);
        }
    }
    save(argv[2], report);
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
