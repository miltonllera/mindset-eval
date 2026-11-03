import json
import logging
from pathlib import Path
import torch

_logger = logging.getLogger(__name__)
NOT_KNOWN_CLASS = "not_known"


class ClassMapper:
    def __init__(
        self,
        source_clases: list[str],
        target_classes: list[str],
        class_map: dict[str, str | None],
        unmapped_mode='discard'
    ):
        target_classes = target_classes.copy()
        target_classes.append(NOT_KNOWN_CLASS)

        map_idx = []
        set_sizes = [0] * len(target_classes)
        for c in source_clases:
            target_map = class_map[c]
            if target_map is None:
                target_map = NOT_KNOWN_CLASS
            target_idx = target_classes.index(target_map)
            map_idx.append(target_idx)
            set_sizes[target_idx] = set_sizes[target_idx] + 1

        self.source_clases = source_clases
        self.target_classes = target_classes
        self.class_map = class_map
        self.map_idx = torch.tensor(map_idx, dtype=torch.int32)
        self.set_sizes = torch.tensor(set_sizes, dtype=torch.int32)
        self.unmapped_mode = unmapped_mode

    def map_output(self, output_logits):
        with torch.inference_mode():
            probs = torch.softmax(output_logits, dim=1).cpu()
            prob_groups = probs.new_zeros(len(output_logits), len(self.target_classes))
            prob_groups = prob_groups.index_add_(1, self.map_idx, probs)
            prob_groups = prob_groups / self.set_sizes.clamp(1)

            if self.unmapped_mode == 'discard':
                prob_groups[:, -1] = 0.0
                prob_groups = prob_groups / prob_groups.sum(1, keepdim=True)

            output_target = prob_groups.argmax(dim=1)

        output_class_name = [self.target_classes[i] for i in output_target]
        return output_target.numpy(), output_class_name, prob_groups.numpy()


def load_class_mapping(path: str | Path) -> list[str | None]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return list(data.values())

