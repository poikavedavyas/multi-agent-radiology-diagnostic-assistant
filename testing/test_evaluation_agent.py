
import pytest
from unittest.mock import MagicMock

from backend.app.agents.evaluation_agent.evaluator import (
    RadiologyAuditEvaluator,
)


def test_text_fallback_when_images_unavailable():
    evaluator = RadiologyAuditEvaluator(
        vision_model="some-vision-model"
    )

    expected = MagicMock()

    evaluator._call_llm = MagicMock(return_value=expected)

    result = evaluator.evaluate(
        image_path="missing_original.jpg",
        heatmap_path="missing_heatmap.jpg",
        diagnostic_report={"diagnosis": "Pneumonia"},
        explanation={},
        specialist_selected_model="resnet18",
    )

    assert result == expected
    evaluator._call_llm.assert_called_once()

    args = evaluator._call_llm.call_args

    assert args.args[0] == evaluator.text_fallback_model


def test_vision_evaluation_when_images_available(monkeypatch):
    evaluator = RadiologyAuditEvaluator(
        vision_model="some-vision-model"
    )

    monkeypatch.setattr(
        "backend.app.agents.evaluation_agent.evaluator.encode_image_to_base64",
        lambda path: "fake_base64",
    )

    expected = MagicMock()
    evaluator._call_llm = MagicMock(return_value=expected)

    result = evaluator.evaluate(
        image_path="original.jpg",
        heatmap_path="heatmap.jpg",
        diagnostic_report={"diagnosis": "Pneumonia"},
        explanation={},
        specialist_selected_model="resnet18",
    )

    assert result == expected
    assert evaluator._call_llm.call_args.args[0] == "some-vision-model"


def test_vision_failure_uses_text_fallback(monkeypatch):
    evaluator = RadiologyAuditEvaluator(
        vision_model="some-vision-model"
    )

    monkeypatch.setattr(
        "backend.app.agents.evaluation_agent.evaluator.encode_image_to_base64",
        lambda path: "fake_base64",
    )

    evaluator._call_llm = MagicMock(
        side_effect=[Exception("Vision API error"), MagicMock()]
    )

    result = evaluator.evaluate(
        image_path="original.jpg",
        heatmap_path="heatmap.jpg",
        diagnostic_report={"diagnosis": "Pneumonia"},
        explanation={},
        specialist_selected_model="resnet18",
    )

    assert result is not None
    assert evaluator._call_llm.call_count == 2

    assert (
        evaluator._call_llm.call_args_list[0].args[0]
        == "some-vision-model"
    )

    assert (
        evaluator._call_llm.call_args_list[1].args[0]
        == evaluator.text_fallback_model
    )
