#!/usr/bin/env bash
# Aşama 7 ince ayar deneyleri (sırayla). Tüm seçimler paper_dev üzerinde yapılır.
set -e
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
mkdir -p logs/run
for N in 2000 10000 30000 0; do
  NAME=lc_$([ "$N" = 0 ] && echo all || echo $N)
  echo "=== $NAME ==="
  $PY src/train_ce.py --run_name $NAME --n_claims $N > logs/run/train_$NAME.log 2>&1
  grep "paper_dev:" logs/run/train_$NAME.log
done
echo "=== prefix_30000 (ablasyon: başlık ön eki) ==="
$PY src/train_ce.py --run_name prefix_30000 --n_claims 30000 --prefix_title > logs/run/train_prefix_30000.log 2>&1
grep "paper_dev:" logs/run/train_prefix_30000.log

echo "=== prefix_all (tüm train + başlık ön eki) ==="
$PY src/train_ce.py --run_name prefix_all --n_claims 0 --prefix_title > logs/run/train_prefix_all.log 2>&1
grep "paper_dev:" logs/run/train_prefix_all.log
