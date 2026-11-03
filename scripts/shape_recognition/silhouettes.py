import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path if not present
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import polars as pl
import plotly.express as px
import json
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import AnnotatedDataset
from src.utils import get_device, model_transform, init_model
from src.class_mapper import ClassMapper


torch.set_float32_matmul_precision('high')


logging.basicConfig(level=logging.INFO)
_logger = logging.getLogger(__name__)

TEST_COLUMNS = ['Path', 'Class', 'OutlineMode', 'OutlineDistance', 'OutlineScale']
TARGET_COLUMN = 'Class'


def test_model_on_silhouettes(
    model_name: str,
    model: torch.nn.Module,
    annotations_file: Path | str,
    results_folder: Path,
    annotation_mapping_file: str = 'data/imagenet/imagenet_to_silhouettes.json',
    model_classes_file: str = 'data/imagenet/imagenet_synset.json',
    unmapped_mode: str = "not_known",
    batch_size: int = 32,
    filter_expr: str | None = None,
):
    results_folder = results_folder / model_name
    results_folder.mkdir(parents=True, exist_ok=True)

    _logger.info(f"Testing shape recognition for model: <{model_name}> (unmapped_mode={unmapped_mode})")

    device = get_device()
    model = model.eval().to(device=device)

    # 1. Load test dataset to discover target classes
    annotations = pl.read_csv(annotations_file)
    if filter_expr is not None:
        annotations = annotations.filter(eval(filter_expr))

    if TARGET_COLUMN not in annotations.columns:
        raise ValueError(
            f"Target column <{TARGET_COLUMN}> not found in annotation file <{annotations_file}>"
        )

    dataset_target_classes = sorted(annotations[TARGET_COLUMN].unique().to_list())
    _logger.info(f"Found {len(dataset_target_classes)} target dataset classes.")

    avail_columns = [col for col in TEST_COLUMNS if col in annotations.columns]
    if 'Path' not in avail_columns or TARGET_COLUMN not in avail_columns:
        avail_columns = ['Path', TARGET_COLUMN] + [
            c for c in annotations.columns if c not in ['Path', TARGET_COLUMN]
        ]

    test_dataset = AnnotatedDataset(
        annotations_file=annotations_file,
        test_columns=avail_columns,
        transform=model_transform(model),
        filter_expr=filter_expr,
    )
    dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 2. Load model output class names
    with open(model_classes_file, 'r', encoding='utf-8') as f:
        model_classes = json.load(f)

    # 3. Resolve class correspondence
    with open(annotation_mapping_file, 'r', encoding='utf-8') as f:
        class_map_dict = json.load(f)

    class_mapper = ClassMapper(
        model_classes,
        dataset_target_classes,
        class_map_dict,
        unmapped_mode=unmapped_mode,
    )

    # 4. Evaluation Loop
    all_records = []
    n = 0
    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=model_name):
            images = batch['Image'].to(device)
            targets = batch[TARGET_COLUMN]

            logits = model(images)
            pred_indices, pred_class_name, probs = class_mapper.map_output(logits)

            batch_size_cur = len(images)
            for i in range(batch_size_cur):
                target_class, pred_class = targets[i], pred_class_name[i]
                is_correct = int(pred_class == target_class)

                record = {
                    'SampleID': n + i,
                    'Path': batch.get('Path', [''])[i],
                    'Target': target_class,
                    'Prediction': pred_class,
                    'Correct': is_correct,
                    'Confidence': probs[i, pred_indices[i]].item(),
                }
                for col in avail_columns:
                    if col not in ['Path', TARGET_COLUMN] and col in batch:
                        record[col] = batch[col][i]

                all_records.append(record)
            n += batch_size_cur

    df = pl.DataFrame(all_records)
    predictions_file_path = results_folder / f"predictions_{unmapped_mode}.csv"
    df.write_csv(predictions_file_path)

    # 5. Summarize metrics
    overall_acc = df['Correct'].mean()
    _logger.info(
        f"Overall Accuracy for <{model_name}> (mode={class_mapper.unmapped_mode}): "
        f"{overall_acc * 100:.2f}%"
    )

    per_class_df = df.group_by('Target').agg([
        pl.col('Correct').mean().alias('Accuracy'),
        pl.col('Correct').count().alias('SampleCount'),
    ]).sort('Target')

    summary_file_path = results_folder / f"per_class_accuracy_{unmapped_mode}.csv"
    per_class_df.write_csv(summary_file_path)

    fig = px.bar(
        per_class_df.to_dict(as_series=False),
        x='Target',
        y='Accuracy',
        title=f"Accuracy per Class for {model_name} [{unmapped_mode}] (Overall: {overall_acc*100:.1f}%)",
        labels={'Target': 'Dataset Class', 'Accuracy': 'Accuracy'},
    )

    fig.write_image(results_folder / f"accuracy_vs_class_{unmapped_mode}.png")

    _logger.info(f"Finished evaluation. Saved results to: <{results_folder}>")
    return predictions_file_path


def main(
    annotations_file,
    model_names,
    annotation_mapping_file = 'data/imagenet/imagenet_to_silhouettes.json',
    model_classes_file = 'data/imagenet/imagenet_synset.json',
    results_folder='data/results/silhouettes',
    unmapped_mode='not_known',
    batch_size=32,
    overwrite_recordings=False,
):
    _logger.info(f"Loading models for silhouette shape recognition evaluation (unmapped_mode={unmapped_mode})...")
    results_folder = Path(results_folder)
    results_folder.mkdir(parents=True, exist_ok=True)

    for model_name in model_names:
        model_results_dir = results_folder / model_name
        predictions_file = model_results_dir / f"predictions_{unmapped_mode}.csv"

        if not predictions_file.exists() or overwrite_recordings:
            model = init_model(model_name)
            test_model_on_silhouettes(
                model_name=model_name,
                model=model,
                annotations_file=annotations_file,
                results_folder=results_folder,
                annotation_mapping_file=annotation_mapping_file,
                model_classes_file=model_classes_file,
                unmapped_mode=unmapped_mode,
                batch_size=batch_size,
            )
        else:
            _logger.info(f"Results for <{model_name}> ({unmapped_mode}) already exist at <{predictions_file}>. Use --overwrite_recordings to re-run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate shape classification on silhouette manipulated images.")
    parser.add_argument("--models", type=str, nargs='+', dest='model_names', required=True,
        help="List of model names to evaluate (e.g. resnet50, vit_base_patch16_224)"
    )
    parser.add_argument("--annotations_file", type=str, required=True,
        help="Path to dataset annotations file (CSV)."
    )
    parser.add_argument("--results_folder", type=str, default='data/results/silhouettes',
        help="Directory to store evaluation results."
    )
    parser.add_argument("--annotation_mapping_file", type=str,
        default='data/imagenet/imagenet_to_silhouettes.json',
        help="Optional path to direct class mapping JSON file."
    )
    parser.add_argument("--model_classes_file", type=str,
        default='data/imagenet/imagenet_synset.json',
        help="Optional path to model class names JSON file."
    )
    parser.add_argument("--unmapped_mode", type=str, choices=['not_known', 'discard'], default='discard',
        help="Handling of unmapped model classes: 'not_known' (accumulate into not_known output unit) or 'discard' (mask logits to -inf)."
    )
    parser.add_argument("--batch_size", type=int, default=32,
        help="Batch size for model inference."
    )
    parser.add_argument("--overwrite_recordings", action='store_true',
        help="Overwrite recording results if they already exist."
    )
    args = parser.parse_args()
    main(**vars(args))
