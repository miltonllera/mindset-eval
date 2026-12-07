#!/bin/bash

EXPERIMENTS=(
  nap_vs_mp
  rel_vs_coord
  decomposition
  depth_drawings
  amodal_completion
  emergent_features
)

for EXP in "${EXPERIMENTS[@]}"; do
  if [[ "$EXP" == "decomposition" ]]; then
    PARAMS="--moving-distance 15 65 10"
  else
    PARAMS=""
  fi

  uv run mindset generate $EXP $PARAMS --output-folder data/datasets/low_mid_vision/${EXP}
done
