"""Per-process runtime policy; no global settings, startup hooks or profiles."""
import os


def offline_environment(base=None):
    values=dict(os.environ if base is None else base)
    values.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                  FLOW_LABELING_OFFLINE='1',WANDB_MODE='disabled',WANDB_SILENT='true',DO_NOT_TRACK='1')
    return values
