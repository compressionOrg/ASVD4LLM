#!/bin/bash
set -x
export CUDA_VISIBLE_DEVICES=0

# 0.1 0.2 0.3 0.4 0.5 0.6
ratios=(0)

# model="meta-llama/Llama-2-13b-hf"

# model="meta-llama/Meta-Llama-3-8B"
model="facebook/opt-6.7b"
model_name=$(echo "$model" | awk -F'/' '{print $2}')

run_asvd()
{
    python asvd.py \
    --model_id ${model} \
    --raw_model \
    --alpha 0.5 \
    --n_calib_samples 256 \
    --scaling_method abs_mean \
    --param_ratio_target $1 \
    --eval_tasks "mathqa,piqa,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa" \
    --use_cache >logs/dense/${model_name}_ratio_abs_mean_${1}.log
}


for ratio in "${ratios[@]}"; do
    echo "ratio: $ratio"
    run_asvd $ratio
done


set +x
