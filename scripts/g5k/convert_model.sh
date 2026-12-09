#!/usr/bin/env bash
# CPU job, once: convert NLLB-200 3.3B (the benchmark's revision) to CTranslate2 float16, upload it to the bucket.
#   oarsub -n georeset-convert -p "gpu_count=0" -l nodes=1,walltime=1:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "bash <code>/scripts/g5k/convert_model.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
in_image ct2-transformers-converter \
  --model facebook/nllb-200-3.3B --revision 1a07f7d195896b2114afcb79b7b57ab512e7b43e \
  --output_dir "$WORK/model" --quantization float16 \
  --copy_files tokenizer.json sentencepiece.bpe.model special_tokens_map.json tokenizer_config.json
georeset translate-upload-model "$WORK/model"
