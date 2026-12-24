#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct Profile {
    const char* golongan;
    double mean_kwh;
    double std_kwh;
    double min_kwh;
    double mean_kw;
    double std_kw;
    double min_kw;
};

struct ShardSpec {
    const char* code;
    const char* filename;
    int64_t count;
};

int main() {
    const uint64_t SEED = 100; // 3 digit terakhir NIM 2330511100
    std::mt19937_64 rng(SEED);

    const std::vector<Profile> profiles = {
        {"R1-900",   115.0,  22.0,   20.0, 0.55, 0.12, 0.15},
        {"R1-1300",  265.0,  42.0,  100.0, 1.05, 0.18, 0.40},
        {"R2-3500",  560.0,  75.0,  280.0, 2.45, 0.35, 1.10},
        {"B2-6600", 1180.0, 145.0,  650.0, 4.80, 0.55, 2.50},
        {"I2-14000",2150.0, 210.0, 1300.0, 9.20, 0.85, 5.20}
    };

    // Proporsi golongan: R1-900 30%, R1-1300 30%, R2-3500 20%, B2-6600 13%, I2-14000 7%
    std::discrete_distribution<int> prof_dist({30, 30, 20, 13, 7});

    const std::vector<ShardSpec> shards = {
        {"SUMATERA", "data/sumatera.csv", 250000},
        {"JAWABALI", "data/jawabali.csv", 550000},
        {"INDOTIM",  "data/indotim.csv",  200000}
    };

    std::vector<std::normal_distribution<double>> kwh_dists;
    std::vector<std::normal_distribution<double>> kw_dists;
    for (const auto& p : profiles) {
        kwh_dists.emplace_back(p.mean_kwh, p.std_kwh);
        kw_dists.emplace_back(p.mean_kw, p.std_kw);
    }

    int64_t next_id = 1;
    std::vector<int64_t> counts(profiles.size(), 0);

    for (const auto& shard : shards) {
        std::ofstream out(shard.filename, std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
            std::cerr << "Gagal membuka file output: " << shard.filename << "\n";
            return 1;
        }
        out << "id_meter,region_code,golongan_tarif,konsumsi_kwh,beban_puncak_kw\n";
        out << std::fixed << std::setprecision(2);

        std::string buffer;
        buffer.reserve(1 << 20); // 1 MB buffer

        for (int64_t i = 0; i < shard.count; ++i) {
            int p_idx = prof_dist(rng);
            const auto& p = profiles[p_idx];
            double kwh = std::max(p.min_kwh, kwh_dists[p_idx](rng));
            double kw  = std::max(p.min_kw,  kw_dists[p_idx](rng));
            counts[p_idx]++;

            out << next_id++ << ','
                << shard.code << ','
                << p.golongan << ','
                << kwh << ','
                << kw << '\n';
        }
        out.close();
        std::cout << "[OK] Generated " << shard.filename << " (" << shard.count << " baris)\n";
    }

    std::cout << "\nDistribusi Golongan Tarif (Total " << (next_id - 1) << " baris, seed=" << SEED << "):\n";
    for (size_t i = 0; i < profiles.size(); ++i) {
        std::cout << "  - " << std::setw(8) << std::left << profiles[i].golongan
                  << ": " << counts[i] << " baris\n";
    }
    return 0;
}
