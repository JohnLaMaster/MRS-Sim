#!/bin/bash
# 10000 spectra from the joint (ALL) fits, with metabolite-level SNRs and parameter-level CRLBs
# (CRLB settings: "crlb_cfg" in src/config/cows_withMM_ALL_CRLB.json; see src/crlb.py)
cd /home/john/Documents/Repositories/MRS-Sim
OUT=./dataset/COWS_withMM/foundations
python sim_COWS.py --config_file ./src/config/cows_withMM_ALL_CRLB.json --savedir $OUT \
    --stepSize 1000 --batchSize 10000 > $OUT/sim_ALL_CRLB.log 2>&1 \
  && python dataset/COWS_withMM/export_snr.py $OUT/dataset_spectra_0.mat
