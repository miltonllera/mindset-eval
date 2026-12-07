#!/bin/bash

MODELS=(
  "resnet50s.gluon_in1k resnet101.gluon_in1k resnext101_32x8d.fb_swsl_ig1b_ft_in1k resnext101_32x4d.fb_swsl_ig1b_ft_in1k"
  "convnext_tiny.fb_in1k convnext_base.fb_in1k convnext_large.fb_in1k convnext_base.clip_laion2b_augreg_ft_in1k convnext_large_mlp.clip_laion2b_augreg_ft_in1k_384 convnext_xlarge.fb_in22k_ft_in1k"
  "vit_base_patch16_clip_224.openai_ft_in12k_in1k vit_large_patch14_clip_224.laion2b_ft_in12k_in1k vit_large_patch14_clip_224.openai_ft_in12k_in1k"
  "deit3_base_patch16_224.fb_in1k deit3_medium_patch16_224.fb_in1k deit3_large_patch16_224.fb_in22k_ft_in1k"
  "focalnet_base_lrf.ms_in1k focalnet_base_srf.ms_in1k"
  "swin_base_patch4_window7_224.ms_in1k swin_s3_base_224.ms_in1k swinv2_base_window12to16_192to256.ms_in22k_ft_in1k"
)


EXPERIMENTS=(
  textured
  navon-shapes
  composite-lines
  composite-letters
)

for EXP in "${EXPERIMENTS[@]}"; do

  uv run python -m scripts.shape_recognition.silhouettes \
    --annotations_file "data/datasets/shape_recognition/${EXP}/annotation.csv" \
    --models ${MODELS[@]} \
    --model_classes_file "data/imagenet/imagenet_synset.json" \
    --annotation_mapping_file  "data/imagenet/imagenet_to_silhouettes.json" \
    --batch_size 128 \
    --overwrite_recordings \
    --results_folder data/results/${EXP}

done

