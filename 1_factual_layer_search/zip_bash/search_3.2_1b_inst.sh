set -e
REL_TOP=0.1
TEMP=1.0
DATA="/SSD/hoeng/tfqa"

MODEL="meta-llama/Llama-3.2-1B-Instruct"
BASE_OUT="./factual_layer_result/3.2_1b_inst"
LAYER_DIR="./factual_layer_candidate/3.2_1b_inst"

mkdir -p "${BASE_OUT}/log" "${BASE_OUT}/output"

mapfile -t layers < <(
  ls -1 "${LAYER_DIR}"/*.txt 2>/dev/null \
  | xargs -n1 basename \
  | sed 's/\.txt$//' \
  | sort -n
)

if [ ${#layers[@]} -eq 0 ]; then
  echo "No layer files found"
  exit 1
fi

idx=0
while [ $idx -lt ${#layers[@]} ]; do
  for gpu in 0 1 2 3 4 5 6 7; do
    [ $idx -ge ${#layers[@]} ] && break

    layer="${layers[$idx]}"
    CUDA_VISIBLE_DEVICES=$gpu \
    python tfqa_mc.py \
        --model-name "$MODEL" \
        --sleb_list "${LAYER_DIR}/${layer}.txt" \
        --data-path "$DATA" \
        --output-path "${BASE_OUT}/output/pruning_layer_${layer}" \
        > "${BASE_OUT}/log/pruning_layer_${layer}.log" 2>&1 &

    idx=$((idx + 1))
  done
  wait
done

echo "Done"