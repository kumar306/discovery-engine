"""DeBERTa on the gpu with PyTorch in fp16: the runtime the gpu box uses.

Measured on the T4 (2026-12-07, 200 products): onnx runtime fp32 about 1.46 s, PyTorch fp32 about
1.42 s, PyTorch fp16 about 0.50 s, with the same top 10 as onnx and a largest score difference of
0.0005. So the gpu runs the model in fp16 through PyTorch. It looks like an onnx session to the
model code (run(["logits"], inputs) -> [logits]), so the scoring loop and its tests stay the same.

PyTorch is only in the gpu image; nothing else imports this module.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification


class TorchFp16Session:
    """The training checkpoint on cuda; logits computed under fp16 autocast, returned as float32."""

    def __init__(self, model_dir: Path) -> None:
        # config.json of the base model with a four class head, and the fine tuned weights
        config = AutoConfig.from_pretrained(model_dir, num_labels=4)
        model = AutoModelForSequenceClassification.from_config(config)
        state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in state.items()}, strict=True
        )
        self._model = model.cuda().eval()

    def run(self, outputs: list[str], inputs: dict[str, np.ndarray]) -> list[Any]:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            logits = self._model(
                input_ids=torch.from_numpy(inputs["input_ids"]).cuda(),
                attention_mask=torch.from_numpy(inputs["attention_mask"]).cuda(),
            ).logits
        return [logits.float().cpu().numpy()]

    def get_providers(self) -> list[str]:
        return ["CUDAExecutionProvider"]
