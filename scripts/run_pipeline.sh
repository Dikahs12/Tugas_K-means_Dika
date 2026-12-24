#!/usr/bin/env bash
set -euo pipefail

DB="smartgrid_db"
USER="dika_admin"

mkdir -p bin data output

echo "=== [1/6] Compile Generator C++ & K-Means CUDA (sm_86 RTX 2050) ==="
g++ -O3 -std=c++17 src/gen_smartgrid.cpp -o bin/gen_smartgrid
nvcc -O3 -arch=sm_86 -std=c++17 src/kmeans_cuda.cu -o bin/kmeans_cuda

echo "=== [2/6] Generate 1.000.000 Baris Data Smart Grid (seed=100) ==="
./bin/gen_smartgrid

echo "=== [3/6] Ingest Data ke 3 Shard PostgreSQL 16 ==="
for pair in "pg_shard_sumatera_dika:data/sumatera.csv" "pg_shard_jawabali_dika:data/jawabali.csv" "pg_shard_indotim_dika:data/indotim.csv"; do
  CT="${pair%%:*}"
  CSV="${pair##*:}"
  echo "Loading $CSV -> $CT ..."
  docker exec -i "$CT" psql -U "$USER" -d "$DB" -v ON_ERROR_STOP=1 \
    -c "TRUNCATE TABLE meteran_listrik;"
  docker exec -i "$CT" psql -U "$USER" -d "$DB" -v ON_ERROR_STOP=1 \
    -c "COPY meteran_listrik (id_meter, region_code, golongan_tarif, konsumsi_kwh, beban_puncak_kw) FROM STDIN WITH (FORMAT csv, HEADER true);" < "$CSV"
done

echo "=== [4/6] Extract Gabungan dari 3 Shard -> data/extracted_meters.csv ==="
echo "id_meter,region_code,golongan_tarif,konsumsi_kwh,beban_puncak_kw" > data/extracted_meters.csv
for CT in pg_shard_sumatera_dika pg_shard_jawabali_dika pg_shard_indotim_dika; do
  docker exec -i "$CT" psql -U "$USER" -d "$DB" -c \
    "COPY (SELECT id_meter, region_code, golongan_tarif, konsumsi_kwh, beban_puncak_kw FROM meteran_listrik ORDER BY id_meter) TO STDOUT WITH (FORMAT csv);" \
    >> data/extracted_meters.csv
done
echo "Total baris terekstrak (termasuk header): $(wc -l < data/extracted_meters.csv)"

echo "=== [5/6] Jalankan Benchmark K-Means (CPU vs GPU Naive vs GPU Shared Mem) ==="
./bin/kmeans_cuda data/extracted_meters.csv output

echo "=== [6/6] Write-Back cluster_id ke 3 Shard PostgreSQL 16 ==="
awk -F, 'NR==1 || ($1>=1 && $1<=250000)' output/cluster_assignments.csv > output/assign_sumatera.csv
awk -F, 'NR==1 || ($1>=250001 && $1<=800000)' output/cluster_assignments.csv > output/assign_jawabali.csv
awk -F, 'NR==1 || ($1>=800001 && $1<=1000000)' output/cluster_assignments.csv > output/assign_indotim.csv

for pair in "pg_shard_sumatera_dika:output/assign_sumatera.csv" "pg_shard_jawabali_dika:output/assign_jawabali.csv" "pg_shard_indotim_dika:output/assign_indotim.csv"; do
  CT="${pair%%:*}"
  CSV="${pair##*:}"
  echo "Updating cluster_id pada $CT ..."
  {
    echo "CREATE TEMP TABLE tmp_cls (id_meter BIGINT PRIMARY KEY, cluster_id INTEGER);"
    echo "COPY tmp_cls (id_meter, cluster_id) FROM STDIN WITH (FORMAT csv, HEADER true);"
    cat "$CSV"
    echo '\.'
    echo "UPDATE meteran_listrik m SET cluster_id = t.cluster_id, updated_at = NOW() FROM tmp_cls t WHERE m.id_meter = t.id_meter;"
  } | docker exec -i "$CT" psql -U "$USER" -d "$DB" -v ON_ERROR_STOP=1 >/dev/null
done

echo ""
echo "=== Verifikasi Distribusi Cluster di 3 Shard PostgreSQL ==="
for CT in pg_shard_sumatera_dika pg_shard_jawabali_dika pg_shard_indotim_dika; do
  echo "--- $CT ---"
  docker exec -i "$CT" psql -U "$USER" -d "$DB" -c \
    "SELECT cluster_id, COUNT(*) AS jumlah_meter, ROUND(AVG(konsumsi_kwh)::numeric, 2) AS avg_kwh, ROUND(AVG(beban_puncak_kw)::numeric, 2) AS avg_kw FROM meteran_listrik GROUP BY cluster_id ORDER BY cluster_id;"
done

echo "=== Generate Grafik Laporan ==="
python3 scripts/plot_results.py
echo "SELESAI SEMUA!"
