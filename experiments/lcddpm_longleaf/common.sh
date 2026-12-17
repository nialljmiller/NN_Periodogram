# Sourced by every stage and job script of the NN_Periodogram synthetic-data experiment.
export PY=/hickory/users/n/i/nillmill/lcddpm/venv/bin/python
export CODE=/hickory/users/n/i/nillmill/nnp/code            # copy of ~/NN_Periodogram (branch arch-search 315fe40) + zero-val patch
export EXP=/hickory/users/n/i/nillmill/nnp/exp
export SHARDS=/hickory/users/n/i/nillmill/lcddpm/data/shards
export SAMPLE=/hickory/users/n/i/nillmill/nnp/bench/bench_val_sample_mac.npz   # 2,320 val stars (behind every published val number)
export GAIA=/hickory/users/n/i/nillmill/nnp/bench/gaia_confirmed_benchmark.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NN_PERIODOGRAM_CACHE=/hickory/users/n/i/nillmill/nnp/cache   # nothing should be downloaded; weights are always passed explicitly

gpu_check() {
    # rule: check GPU load right before every GPU launch; abort if anything else uses the GPU
    nvidia-smi || { echo "nvidia-smi failed"; return 1; }
    local apps util
    apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ -n "$apps" ] || [ "${util:-0}" -gt 10 ]; then
        echo "GPU BUSY (util ${util}%): ${apps}"; return 1
    fi
    echo "GPU free (util ${util}%)"
}

start_monitor() {   # GPU + RAM every 60 s into $1
    ( while true; do
        echo "$(date +%F_%T) gpu[util%,MiB,C,W]: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits 2>&1)  ram[used,avail MB]: $(free -m | awk 'NR==2{print $3","$7}')"
        sleep 60
      done ) >> "$1" 2>&1 &
    MONITOR_PID=$!
}
