#!/bin/bash

EXPERIMENTS=(
  textured
  navon-shapes
  composite-lines
  composite-letters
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
    textured)
      GENERATOR="manipulated_textures"
PARAMS=(
        --texture-mode flat lines grid checkerboard dots
        --texture-spacing 5 10 15
        --texture-scale 3
      )
      ;;
    navon-shapes)
      GENERATOR="manipulated_textures"
PARAMS=(
        --texture-mode asset_shape
        --texture-asset-image "${NAVON_ASSETS[@]}"
        --texture-spacing 30
        --texture-scale 15 20 25
      )
      ;;
    composite-lines)
      GENERATOR="composite_textures"
PARAMS=(
        --fg-texture-mode lines
        --bg-texture-mode lines
        --fg-texture-angle 0 30 60 90
        --bg-texture-angle 0 30 60 90
        --fg-texture-scale 4
        --bg-texture-scale 4
      )
      ;;
    composite-letters)
      GENERATOR="composite_textures"
PARAMS=(
        --fg-texture-mode letters
        --bg-texture-mode letters
        --fg-texture-text G Q X S F V
        --bg-texture-text O
        --fg-texture-scale 15
        --bg-texture-scale 15
        --fg-texture-angle 0
        --bg-texture-angle 0
      )
      ;;
  esac

  uv run mindset generate "$GENERATOR" \
    --canvas-size 1024 1024 \
    "${PARAMS[@]}" \
    --output-folder "data/datasets/shape_recognition/${EXP}"
done
