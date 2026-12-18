import os
import re

import torch
from torch.utils.data import Dataset


class R1Dataset(Dataset):
    def __init__(self, data_dir, nsamples, return_metadata=False):
        self.data_dir = data_dir
        self.return_metadata = return_metadata
        # Preserve the sample selection used to produce the released target
        # checkpoints: the original cache loader accepted two-digit sample
        # ids only, so nsamples=128 resolves to sample_0 through sample_99.
        self.file_list = sorted(
            name
            for name in os.listdir(data_dir)
            if name.endswith(".pt")
            and (match := re.match(r"sample_(\d{1,2})_", name))
            and 0 <= int(match.group(1)) <= nsamples - 1
        )

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        name = self.file_list[index]
        sample = torch.load(os.path.join(self.data_dir, name), map_location="cpu", weights_only=True)
        if not self.return_metadata:
            return sample
        layer_match = re.search(r"_layer_(\d+)_", name)
        if layer_match is None:
            raise ValueError(f"cannot parse layer id from {name}")
        return {
            "sample": sample,
            "layer_id": int(layer_match.group(1)),
            "is_qproj": "self_attn_q_proj" in name,
        }


class R2Dataset(Dataset):
    def __init__(self, data_path, nsamples, device):
        data = torch.load(data_path, map_location=device, weights_only=True)[:nsamples]
        self.data = data[torch.randperm(data.size(0))]
        self.data = self.data[:, torch.randperm(self.data.size(1))]

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, index):
        return self.data[index]
