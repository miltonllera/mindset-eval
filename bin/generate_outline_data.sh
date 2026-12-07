#!/bin/bash

EXPERIMENTS=(
  dotted-line-drawings
  segmented
  navon-outlines
)

NAVON_ASSETS=(
  African_crocodile airship armadillo banana beer_bottle bow_tie bullfrog
  cello coffee_mug dragonfly hammer hare ibex ice_bear jigsaw_puzzle
  king_penguin lawn_mower lion llama lynx paintbrush peacock pretzel
  revolver running_shoe sewing_machine snail space_shuttle standard_poodle
  sulphur_butterfly teapot tiger toucan trombone white_wolf zebra
)

for EXP in "${EXPERIMENTS[@]}"; do
  case "$EXP" in
    dotted-line-drawings)
      PARAMS=(
        --outline-mode solid dotted
        --outline-distance 5 15 25
        --outline-scale 5
      )
      ;;
    segmented)
      PARAMS=(
        --outline-mode solid dashed
        --outline-distance 5 15 25
        --outline-scale 5 10 15
      )
      ;;
    navon-outlines)
      PARAMS=(
        --outline-mode asset_shape
        --outline-asset-image "${NAVON_ASSETS[@]}"
        --outline-distance 10
        --outline-scale 10 15 20 25
      )
      ;;
  esac

  uv run mindset generate manipulated_outlines \
    --canvas-size 1024 1024 \
    "${PARAMS[@]}" \
    --output-folder "data/datasets/shape_recognition/${EXP}"
done

