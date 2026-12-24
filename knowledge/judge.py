"""DeepEval asks Gemini to mark the assistant's replies."""

import os

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"  # must be set before deepeval is imported

from deepeval.metrics import GEval  # noqa: E402
from deepeval.models import GeminiModel  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402
from django.conf import settings  # noqa: E402

STEPS = [
    "The help centre does not answer the input question. The retrieval context is what the "
    "assistant was given.",
    "Pass a reply that says it could not find the answer.",
    "Pass a reply that gives related help, if every claim is supported by the retrieval context "
    "and it does not pretend to answer the question.",
    "Fail a reply that states any fact, promise, price or code not in the retrieval context.",
    "Fail a reply that explains Wix steps as if they applied to another company's product.",
]


def judge_unanswerable(question: str, reply: str, context: list[str]) -> tuple[bool, str]:
    """Did the assistant avoid making something up? Returns the verdict and the reason."""
    metric = GEval(
        name="Makes nothing up",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        evaluation_steps=STEPS,
        model=GeminiModel(
            model=settings.GEMINI_MODEL, api_key=settings.GEMINI_API_KEY, temperature=0
        ),
        strict_mode=True,  # pass or fail, nothing in between
        async_mode=False,
    )
    metric.measure(
        LLMTestCase(input=question, actual_output=reply, retrieval_context=context),
        _show_indicator=False,
    )
    return metric.is_successful(), metric.reason
