#!/bin/bash
# Step 3 of 3: simulate 10000 spectra per dataset (run after run_fits.sh has finished)
# SNR is linear, uniform(5,30), relative to Cr. Per-metabolite SNRs are exported to *_SNR.mat/.csv.
cd /home/john/Documents/Repositories/MRS-Sim
for R in OCC PAR PFC ALL; do
  OUT=./dataset/COWS_withMM/spectra_$R
  python sim_COWS.py --config_file ./src/config/cows_withMM_$R.json --savedir $OUT \
      --stepSize 1000 --batchSize 10000 > ./dataset/COWS_withMM/logs/sim_$R.log 2>&1 \
    && python dataset/COWS_withMM/export_snr.py $OUT/dataset_spectra_0.mat \
    || echo "FAILED $R"
done
