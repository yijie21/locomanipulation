"""Build the fine-tuning config without invoking training or writing output."""
from pathlib import Path
import sys,json
import finetune
from base import CONFIG
def inspect_only(config):
 tag=CONFIG['embodiment']
 entry=config.data.datasets[0]
 assert entry.embodiment_tag==tag
 m=config.data.modality_configs[tag]
 assert m['video'].modality_keys==['head_camera_left']
 assert m['action'].modality_keys==['motion_token','left_hand_close','right_hand_close']
 p=Path(config.training.start_from_checkpoint)
 assert (p/'model-00001-of-00002.safetensors').resolve().parent==Path(CONFIG['checkpoint'])
 print('CONFIG_OK',p,tag,m['action'].modality_keys)
if __name__=='__main__':
 sys.argv=['finetune.py','--dataset-path',str(Path(CONFIG['checkpoint']).parents[2]/'datasets/locoman_36tasks_base'),'--output-dir','logs']
 finetune.run=inspect_only
 finetune.main()
