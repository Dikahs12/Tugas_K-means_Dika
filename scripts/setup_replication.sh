#!/usr/bin/env bash
set -euo pipefail

DB="smartgrid_db"
USER="dika_admin"
PASS="dikapass"

echo "[1/5] Membuat skema master_tarif_zona dan meteran_listrik pada 3 shard..."
for pair in "pg_shard_sumatera_dika:SUMATERA" "pg_shard_jawabali_dika:JAWABALI" "pg_shard_indotim_dika:INDOTIM"; do
  CT="${pair%%:*}"
  REG="${pair##*:}"
  docker exec -i "$CT" psql -U "$USER" -d "$DB" -v ON_ERROR_STOP=1 << SQL
CREATE TABLE IF NOT EXISTS master_tarif_zona (
    region_code VARCHAR(16) PRIMARY KEY,
    nama_grid VARCHAR(64) NOT NULL,
    tarif_per_kwh NUMERIC(10, 2) NOT NULL,
    aktif BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS meteran_listrik (
    id_meter BIGINT PRIMARY KEY,
    region_code VARCHAR(16) NOT NULL CHECK (region_code = '$REG'),
    golongan_tarif VARCHAR(16) NOT NULL,
    konsumsi_kwh DOUBLE PRECISION NOT NULL CHECK (konsumsi_kwh >= 0),
    beban_puncak_kw DOUBLE PRECISION NOT NULL CHECK (beban_puncak_kw >= 0),
    cluster_id INTEGER,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
SQL
done

echo "[2/5] Seed data referensi dan buat publication di pg_shard_sumatera_dika..."
docker exec -i pg_shard_sumatera_dika psql -U "$USER" -d "$DB" -v ON_ERROR_STOP=1 << 'SQL'
INSERT INTO master_tarif_zona (region_code, nama_grid, tarif_per_kwh, aktif)
VALUES
  ('SUMATERA', 'Grid Sumatera', 1444.70, TRUE),
  ('JAWABALI', 'Grid Jawa-Bali', 1444.70, TRUE),
  ('INDOTIM',  'Grid Indonesia Timur', 1444.70, TRUE)
ON CONFLICT (region_code) DO NOTHING;

DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_publication WHERE pubname = 'pub_tarif_dika') THEN CREATE PUBLICATION pub_tarif_dika FOR TABLE master_tarif_zona; END IF; END $$;
SQL

echo "[3/5] Membuat subscription pada pg_shard_jawabali_dika dan pg_shard_indotim_dika..."
for pair in "pg_shard_jawabali_dika:sub_tarif_jawabali_dika" "pg_shard_indotim_dika:sub_tarif_indotim_dika"; do
  CT="${pair%%:*}"
  SUB="${pair##*:}"
  EXISTS=$(docker exec -i "$CT" psql -U "$USER" -d "$DB" -tAc "SELECT 1 FROM pg_subscription WHERE subname = '$SUB';" | tr -d '[:space:]')
  if [ "$EXISTS" != "1" ]; then
    docker exec -i "$CT" psql -U "$USER" -d "$DB" -v ON_ERROR_STOP=1 -c \
      "CREATE SUBSCRIPTION $SUB CONNECTION 'host=pg_shard_sumatera_dika port=5432 dbname=$DB user=$USER password=$PASS' PUBLICATION pub_tarif_dika WITH (copy_data = true);"
  else
    echo "Subscription $SUB sudah ada, skip."
  fi
done

sleep 3
echo "[4/5] Verifikasi sinkronisasi awal di ketiga shard:"
for CT in pg_shard_sumatera_dika pg_shard_jawabali_dika pg_shard_indotim_dika; do
  echo "--- $CT ---"
  docker exec -i "$CT" psql -U "$USER" -d "$DB" -c "SELECT region_code, nama_grid, tarif_per_kwh, aktif FROM master_tarif_zona ORDER BY region_code;"
done

echo "[5/5] Uji replikasi live (UPDATE di Sumatera -> cek di Jawa-Bali & Indotim)..."
docker exec -i pg_shard_sumatera_dika psql -U "$USER" -d "$DB" -c "UPDATE master_tarif_zona SET tarif_per_kwh = 1499.00, updated_at = NOW() WHERE region_code = 'SUMATERA';"
sleep 2
for CT in pg_shard_jawabali_dika pg_shard_indotim_dika; do
  echo "--- Nilai terbaru di $CT ---"
  docker exec -i "$CT" psql -U "$USER" -d "$DB" -c "SELECT region_code, tarif_per_kwh, updated_at FROM master_tarif_zona WHERE region_code = 'SUMATERA';"
done
echo "--- Kembalikan ke tarif normal 1444.70 ---"
docker exec -i pg_shard_sumatera_dika psql -U "$USER" -d "$DB" -c "UPDATE master_tarif_zona SET tarif_per_kwh = 1444.70, updated_at = NOW() WHERE region_code = 'SUMATERA';"
