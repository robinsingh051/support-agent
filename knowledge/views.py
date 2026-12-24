import json
import logging
from time import perf_counter

from django import forms
from django.http import HttpResponseBadRequest, StreamingHttpResponse
from django.shortcuts import get_object_or_404, render
from django.template.defaultfilters import pluralize
from django.template.loader import render_to_string
from django.views.decorators.http import require_POST
from groq import GroqError

from .assistant import graph, is_real
from .models import Tenant

logger = logging.getLogger(__name__)

EXAMPLES = [
    "How do I cancel a business email?",
    "Can I get a refund for a domain?",
    "Can Wix file my GST return for me?",
]


class QuestionForm(forms.Form):
    question = forms.CharField(max_length=300)  # each question uses up some of the daily quota


def home(request):
    return render(request, "home.html", {"examples": EXAMPLES})


@require_POST
def ask(request):
    """Answer one question, and report each step while it happens."""
    form = QuestionForm(request.POST)
    if not form.is_valid():
        return HttpResponseBadRequest("Send a question of up to 300 characters.")
    tenant = get_object_or_404(Tenant, slug="wix")
    messages = run_steps(tenant, form.cleaned_data["question"])
    return StreamingHttpResponse(
        (json.dumps(message) + "\n" for message in messages),  # one message per line
        content_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},  # send at once
    )


def run_steps(tenant: Tenant, question: str):
    """Turn each finished LangGraph node into messages for the page.

    The answer itself is sent only at the end, after its quotes are checked.
    """
    chunks = []
    yield {"started": "Search the help centre"}
    clock = perf_counter()
    try:
        for update in graph.stream({"tenant": tenant, "question": question}, stream_mode="updates"):
            [(node, change)] = update.items()
            seconds = perf_counter() - clock
            if node == "search":
                chunks = change["chunks"]
                titles = list(dict.fromkeys(chunk.article.title for chunk in chunks))
                found = f"Found {len(titles)} article{pluralize(titles)}"
                yield {"finished": found, "seconds": seconds, "items": titles}
                yield {"started": "Write an answer"}
            elif node == "write":
                draft = change["draft"]
                if draft.answered and draft.parts:
                    total = len(draft.parts)
                    yield {
                        "finished": f"Drafted, with {total} quote{pluralize(total)}",
                        "seconds": seconds,
                    }
                    yield {"started": "Check the quotes"}
                    clock = perf_counter()
                    real = sum(is_real(part, chunks) for part in draft.parts)
                    checked = f"{real} of {total} found in the articles"
                    yield {"finished": checked, "seconds": perf_counter() - clock}
                else:
                    yield {"finished": "The articles do not answer this", "seconds": seconds}
            else:
                yield {"reply": render_to_string("reply.html", {"reply": change})}
            clock = perf_counter()
    except GroqError:
        logger.exception("Groq did not answer")
        yield {"finished": "No reply from the AI service", "seconds": perf_counter() - clock}
        yield {"reply": render_to_string("reply.html", {"unavailable": True})}
