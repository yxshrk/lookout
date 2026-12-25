"""The versions of the person detector that the experiments compare."""

import numpy as np

from experiments.common import DETECTOR
from lookout.vision.trained_detector import TrainedDetector, best_device

FILES = {
    "countryside": "runs/detector/checkpoint_best_total.pth",  # fine-tuned on HERIDAL alone
    "final": DETECTOR,  # on HERIDAL and VisDrone: the one that flies
    "overnight": "runs/overnight/new/checkpoint_best_total.pth",
}  # a longer run on the same two, not better


class Published(TrainedDetector):
    """RF-DETR Small as its makers publish it, trained on everyday photos (COCO), keeping only its class "person"."""

    def __init__(self, threshold: float):
        from rfdetr import RFDETRSmall

        self.model = RFDETRSmall(device=best_device())
        self.threshold, self.overlap, self.batch = threshold, 128, 8

    def _predict(self, tiles, threshold):
        found = self.model.predict(tiles, threshold=threshold, include_source_image=False)
        out = []
        for f in found if isinstance(found, list) else [found]:
            person = np.asarray(f.class_id) == 1
            out.append((np.asarray(f.xyxy, float)[person], np.asarray(f.confidence, float)[person]))
        return out


def version(name: str, threshold: float = 0.05) -> TrainedDetector:
    return Published(threshold) if name == "published" else TrainedDetector(FILES[name], threshold)
