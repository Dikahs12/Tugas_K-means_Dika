# Segmentasi Profil Konsumsi Energi Listrik (Distributed PostgreSQL 16 + CUDA)

**Nama:** Moch Dika Herdian Shofa  
**NIM:** 2330511100  

## Ringkasan Studi Kasus
Implementasi segmentasi 1.000.000 data meteran listrik pintar (`seed=100`, `K=5`) menggunakan arsitektur tiga shard PostgreSQL 16 dengan Logical Replication serta komputasi paralel K-Means Clustering pada GPU NVIDIA GeForce RTX 2050 (`sm_86`).

### Arsitektur Shard PostgreSQL 16
| Shard | Port Host | Jumlah Data | Peran Replikasi (`master_tarif_zona`) |
| :--- | :---: | :---: | :--- |
| `pg_shard_sumatera_dika` | `5451` | 250.000 | Publisher (`pub_tarif_dika`) |
| `pg_shard_jawabali_dika` | `5452` | 550.000 | Subscriber (`sub_tarif_jawabali_dika`) |
| `pg_shard_indotim_dika` | `5453` | 200.000 | Subscriber (`sub_tarif_indotim_dika`) |

## Hasil Benchmark (`n = 1.000.000`, `K = 5`, `TOL = 1e-05`)
| Metode | Iter | H2D (ms) | Kernel (ms) | D2H (ms) | Total (ms) | Speedup Total | Speedup Kernel | SSE Z-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CPU_Serial` | 5 | 0.000 | 68.530 | 0.000 | 68.530 | 1.000x | 1.000x | 46313.28 |
| `GPU_CUDA_Naive` | 5 | 2.024 | 5.415 | 1.020 | 8.459 | 8.101x | 12.655x | 46313.28 |
| `GPU_CUDA_SharedMem` | 5 | 2.310 | 1.723 | 1.126 | 5.159 | 13.284x | 39.765x | 46313.28 |

## Visualisasi Hasil
![Perbandingan Waktu Eksekusi dan Speedup](output/benchmark_speedup.png)
![Segmentasi Profil Konsumsi Energi Listrik](output/scatter_smartgrid_clusters.png)

## Cara Menjalankan Ulang
~~~bash
docker compose up -d
./scripts/setup_replication.sh
./scripts/run_pipeline.sh
~~~
