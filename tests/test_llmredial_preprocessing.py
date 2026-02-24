import importlib.util
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "data" / "LLMREDIAL_dataset.py"
    spec = importlib.util.spec_from_file_location("llmredial_dataset", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset = _load_module()


def test_split_at_first_mask_uses_earliest_masked_turn():
    masked = [
        "user: i like sci fi",
        "agent: [MASK] is a classic",
        "user: tell me more about [MASK]",
        "agent: it has great visual effects",
    ]
    cut, label = dataset.split_at_first_mask(masked)

    assert cut == ["user: i like sci fi"]
    assert label == masked[1:]


def test_split_at_first_mask_no_mask_fallback_schema():
    masked = ["turn 1", "turn 2", "turn 3"]
    cut, label = dataset.split_at_first_mask(masked)

    assert isinstance(cut, list)
    assert isinstance(label, list)
    assert cut == ["turn 1"]
    assert label == ["turn 2", "turn 3"]


def test_mask_dialogue_turns_replaces_all_occurrences_per_turn():
    dialogue = ["User: I loved The Matrix, and the matrix was great!"]
    masked = dataset.mask_dialogue_turns("The Matrix", dialogue)

    assert masked == ["user: i loved [MASK] and [MASK] was great"]


def test_normalization_keeps_protocol_expected_cleaning():
    assert dataset.normalize_label("The Matrix: VHS!") == "the matrix:"
    assert dataset.normalize_turn("Agent: The Matrix, please!") == "agent: the matrix please"


def test_no_off_by_one_turn_loss_after_first_mask_split():
    masked = [
        "user: preference statement",
        "agent: [MASK] fits your taste",
        "user: does [MASK] have action",
        "agent: yes it does",
    ]
    cut, label = dataset.split_at_first_mask(masked)

    assert cut == ["user: preference statement"]
    assert label == [
        "agent: [MASK] fits your taste",
        "user: does [MASK] have action",
        "agent: yes it does",
    ]
