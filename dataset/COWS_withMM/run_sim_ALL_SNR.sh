#!/bin/bash
# 10000 spectra from the joint (ALL) fits, with metabolite-level spectral and power SNRs exported
cd /home/john/Documents/Repositories/MRS-Sim
OUT=./dataset/COWS_withMM/spectra_ALL_SNR
python sim_COWS.py --config_file ./src/config/cows_withMM_ALL.json --savedir $OUT \
    --stepSize 1000 --batchSize 10000 > ./dataset/COWS_withMM/logs/sim_ALL_SNR.log 2>&1 \
  && python dataset/COWS_withMM/export_snr.py $OUT/dataset_spectra_0.mat
