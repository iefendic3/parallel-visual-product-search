#include "ann/ivf_flat.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

static ann::Dataset sample() {
    ann::Dataset d;
    d.dimensions = 2;
    d.ids = {"A", "B", "C", "D", "E", "F", "G", "H"};
    d.values = {1,1, 1,2, 2,1, 2,2, 8,8, 8,9, 9,8, 9,9};
    return d;
}

static void compare(const std::vector<ann::Neighbor>& a, const std::vector<ann::Neighbor>& b) {
    assert(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        assert(a[i].row_index == b[i].row_index);
        assert(std::abs(a[i].squared_distance - b[i].squared_distance) < 0.0001f);
    }
}

static void test_parallel() {
    if (!ann::openmp_available()) {
        bool rejected = false;
        try { ann::exact_topk(sample(), {1.f, 1.f}, 1, ann::Backend::openmp); }
        catch (const std::runtime_error&) { rejected = true; }
        assert(rejected);
        return;
    }
#ifdef _OPENMP
    omp_set_dynamic(0);
#endif
    ann::Dataset data;
    data.dimensions = 37; // deliberately not a SIMD-width multiple
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> distribution(-1.f, 1.f);
    for (std::size_t i = 0; i < 1050; ++i) {
        data.ids.push_back(std::to_string(i));
        for (std::size_t d = 0; d < data.dimensions; ++d)
            data.values.push_back(distribution(rng));
    }
    // Duplicate vectors exercise deterministic row-index tie breaking.
    std::copy(data.row(0), data.row(0) + data.dimensions, data.values.begin() + data.dimensions);
    std::vector<float> query(data.row(0), data.row(0) + data.dimensions);
    ann::BuildOptions options;
    options.clusters = 7;
    options.train_size = 340;
    options.iterations = 5;
    const auto serial_index = ann::IvfFlatIndex::build(data, options);
    const auto base_path = std::filesystem::temp_directory_path() / "p24_parallel_reference.ivf";
    const auto parallel_path = std::filesystem::temp_directory_path() / "p24_parallel_candidate.ivf";
    serial_index.save(base_path.string());
    for (int threads : {1, 2, 4}) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        (void)threads;
        options.backend = ann::Backend::openmp;
        const auto parallel_index = ann::IvfFlatIndex::build(data, options);
        parallel_index.save(parallel_path.string());
        std::ifstream baseline(base_path, std::ios::binary), candidate(parallel_path, std::ios::binary);
        assert(std::vector<char>(std::istreambuf_iterator<char>(baseline), {}) ==
               std::vector<char>(std::istreambuf_iterator<char>(candidate), {}));
        for (const auto& scan : {ann::ScanOptions{}, ann::ScanOptions{ann::ScanSchedule::dynamic, 64, 2},
                                 ann::ScanOptions{ann::ScanSchedule::guided, 37, 3}}) {
            for (std::size_t k : {std::size_t{1}, std::size_t{10}, std::size_t{1200}}) {
                compare(ann::exact_topk(data, query, k), ann::exact_topk(data, query, k, ann::Backend::openmp, scan));
                for (std::size_t nprobe : {std::size_t{1}, std::size_t{3}, std::size_t{7}})
                    compare(serial_index.search(query, k, nprobe),
                            serial_index.search(query, k, nprobe, ann::Backend::openmp, scan));
            }
        }
    }
    // Duplicate centroids create empty lists; scanning across their offsets must
    // still handle a single large list, even with k exceeding its size.
    ann::Dataset duplicates;
    duplicates.dimensions = 3;
    for (int i = 0; i < 800; ++i) {
        duplicates.ids.push_back(std::to_string(i));
        duplicates.values.insert(duplicates.values.end(), {1.f, 2.f, 3.f});
    }
    options.clusters = 4;
    options.train_size = 0;
    options.iterations = 2;
    const auto duplicate_index = ann::IvfFlatIndex::build(duplicates, options);
    const std::vector<float> duplicate_query{1.f, 2.f, 3.f};
    for (std::size_t probes : {std::size_t{1}, std::size_t{4}})
        compare(duplicate_index.search(duplicate_query, 900, probes),
                duplicate_index.search(duplicate_query, 900, probes, ann::Backend::openmp));
    std::filesystem::remove(base_path);
    std::filesystem::remove(parallel_path);
}

int main() {
    test_parallel();
    const auto dataset = sample();
    const std::vector<float> query{1.2f, 1.3f};
    const auto exact = ann::exact_topk(dataset, query, 4);
    assert(exact.size() == 4);
    assert(exact[0].row_index == 0);
    assert(exact[1].row_index == 1);

    ann::BuildOptions options;
    options.clusters = 2;
    options.iterations = 30;
    options.train_size = 0;
    auto index = ann::IvfFlatIndex::build(sample(), options);
    assert(index.clusters() == 2);
    assert(index.dataset().size() == 8);
    const auto full = index.search(query, 4, index.clusters());
    assert(full.size() == exact.size());
    for (std::size_t i = 0; i < exact.size(); ++i) {
        assert(full[i].row_index == exact[i].row_index);
        assert(std::abs(full[i].squared_distance - exact[i].squared_distance) < 1e-5f);
    }
    assert(ann::recall_at_k(full, exact, 4) == 1.f);
    const auto approximate = index.search(query, 4, 1);
    assert(!approximate.empty());
    assert(ann::recall_at_k(approximate, exact, 4) >= 0.f);

    const auto path = (std::filesystem::temp_directory_path() / "p24_test_index.ivf").string();
    index.save(path);
    auto restored = ann::IvfFlatIndex::load(path);
    std::filesystem::remove(path);
    const auto again = restored.search(query, 4, 2);
    assert(again.size() == exact.size());
    for (std::size_t i = 0; i < again.size(); ++i) assert(again[i].row_index == exact[i].row_index);

    bool rejected = false;
    try { index.search({1.0f}, 1, 1); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { index.search(query, 3, 0); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
    assert(ann::exact_topk(dataset, query, 50).size() == dataset.size());
    std::cout << "All IVF-Flat tests passed\n";
}
