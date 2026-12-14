from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

if EmbodimentTag.NEW_EMBODIMENT.value not in MODALITY_CONFIGS:
    register_modality_config(
        {
            "video": ModalityConfig(
                delta_indices=[0],
                modality_keys=["head_camera_left"],
            ),
            "state": ModalityConfig(
                delta_indices=[0],
                modality_keys=[
                    "left_leg",
                    "right_leg",
                    "waist",
                    "left_arm",
                    "left_hand",
                    "right_arm",
                    "right_hand",
                    "projected_gravity",
                ],
            ),
            "action": ModalityConfig(
                delta_indices=list(range(40)),
                modality_keys=[
                    "motion_token",
                    "left_hand_close",
                    "right_hand_close",
                ],
                action_configs=[
                    ActionConfig(
                        rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                ],
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.human.task_description"],
            ),
        },
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
    )
