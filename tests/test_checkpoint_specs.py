import pytest
from octo.utils.spec import validate_checkpoint_specs


def test_checkpoint_specs_allow_octo_components_and_nested_specs():
    validate_checkpoint_specs(
        {
            "heads": {
                "action": {
                    "module": "octo.model.components.action_heads",
                    "name": "DiffusionActionHead",
                    "args": [],
                    "kwargs": {},
                }
            },
            "observation_tokenizers": {
                "image": {
                    "module": "octo.model.components.tokenizers",
                    "name": "ImageTokenizer",
                    "args": [],
                    "kwargs": {
                        "encoder": {
                            "module": "octo.model.components.vit_encoders",
                            "name": "SmallStem16",
                            "args": [],
                            "kwargs": {},
                        }
                    },
                }
            },
        }
    )


def test_checkpoint_specs_reject_arbitrary_importable_callables():
    with pytest.raises(ValueError, match="unsupported component"):
        validate_checkpoint_specs(
            {
                "module": "logging",
                "name": "FileHandler",
                "args": [],
                "kwargs": {},
            }
        )
