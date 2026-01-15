#!/bin/bash

while true; do
  if [ -z "$(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then
    echo "GPU 3 is free"
    break
  fi
  echo "GPU 3 is busy, waiting 600s..."
  sleep 600
done

/bin/bash scripts/llama_7b_ratio_fsvd.sh
/bin/bash scripts/llama_7b_ratio_svd.sh
/bin/bash scripts/llama_7b_ratio_asvd.sh
