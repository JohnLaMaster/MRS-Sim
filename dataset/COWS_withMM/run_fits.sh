#!/bin/bash
# Step 1 of 3: fit marginal distributions + Gaussian-copula correlation matrix per region and jointly
cd /home/john/Documents/Repositories/MRS-Sim
DATA=/home/john/Downloads/with_MM
OUT=./dataset/COWS_withMM/fits
KEYS='ampl,ph0,ph1,gaussLB,lorentzLB,freqShift,Cr_SNR,global_freqShift'   # residual_water_ampl excluded by name
declare -A SRC=([OCC]=$DATA/OCC-processed [PAR]=$DATA/PAR-processed [PFC]=$DATA/PFC-processed [ALL]=$DATA)
for R in OCC PAR PFC ALL; do
  python ./src/findParamDist.py --paramPath "${SRC[$R]}" --savedir "$OUT/$R/" --commonDist \
      --bootstrapping '50,100' --findCorr --paramKeys "$KEYS" > ./dataset/COWS_withMM/logs/fit_$R.log 2>&1 &
done
wait
