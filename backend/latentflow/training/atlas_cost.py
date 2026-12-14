"""Small rolling comparison of sampled and ordinary steps in the same run."""
from collections import deque
from pathlib import Path
from statistics import median

import torch


def _memory(device):
    rss = vram = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    if device.type == "cuda":
        vram = torch.cuda.memory_allocated(device) / 1048576
    return rss, vram


class AtlasCost:
    def __init__(self):
        self.baseline = deque(maxlen=8)

    def observe(self, device, ms, sampled):
        current = (ms, *_memory(device))
        if not sampled:
            self.baseline.append(current)
            return
        result = {}
        for i, key in enumerate(("ms", "rss_mib", "cuda_mib")):
            values = [row[i] for row in self.baseline if row[i] is not None]
            if current[i] is not None:
                result[key] = round(current[i], 3)
                if values:
                    result["delta_" + key] = round(current[i] - median(values), 3)
        return result
