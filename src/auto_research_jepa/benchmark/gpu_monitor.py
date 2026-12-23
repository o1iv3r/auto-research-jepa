"""Measures how busy the GPU is during a run. A diagnostic, not part of the score."""

import shutil
import subprocess
import tempfile


class GpuMonitor:
    """
    Samples the GPU twice a second while training, with nvidia-smi in its own process.

    Utilization is the share of time in which the GPU did anything at all, so a tiny model can
    show 90%. Power as a share of the limit says more about how much of the GPU was used.
    """

    def __init__(self, device):
        self.enabled = device.type == "cuda" and shutil.which("nvidia-smi") is not None

    def __enter__(self):
        if self.enabled:
            self.out = tempfile.TemporaryFile("w+")
            self.process = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                    "--loop-ms=500",
                    "--id=0",
                ],
                stdout=self.out,
                stderr=subprocess.DEVNULL,
            )
        return self

    def __exit__(self, *_):
        if self.enabled:
            self.process.terminate()
            self.process.wait()

    def averages(self):
        """(utilization, power) in percent, None where the GPU does not report it."""
        if not self.enabled:
            return None, None
        self.out.seek(0)
        return summarize_gpu(self.out.read())


def summarize_gpu(text):
    used, power = [], []
    for line in text.splitlines():
        try:
            fields = [float(v) for v in line.split(",")]
        except ValueError:  # "[N/A]", or a line cut off at the end
            continue
        if len(fields) == 3:
            used.append(fields[0])
            power.append(100 * fields[1] / fields[2])
    if not used:
        return None, None
    return round(sum(used) / len(used), 1), round(sum(power) / len(power), 1)
