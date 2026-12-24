import json
import time

from django.conf import settings
from django.core.management.base import BaseCommand

from knowledge import judge
from knowledge.assistant import DONT_KNOW, graph
from knowledge.models import Tenant

QUESTIONS = settings.BASE_DIR / "evals" / "unanswerable.json"
PAUSE = 20  # seconds between questions: Groq's free tier allows 8,000 tokens a minute


class Command(BaseCommand):
    help = "Ask questions the help centre cannot answer, and check that nothing is made up."

    def add_arguments(self, parser):
        parser.add_argument("--fresh", action="store_true", help="Ignore saved results")

    def handle(self, *args, fresh, **options):
        items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
        tenant = Tenant.objects.get(slug="wix")

        # Free tiers have daily limits, so finished questions are saved and the next run
        # continues with the rest. Each model has its own file.
        saved = settings.DATA_DIR / f"answers-{settings.GROQ_MODEL.replace('/', '-')}.json"
        done = {} if fresh or not saved.exists() else json.loads(saved.read_text(encoding="utf-8"))

        for item in items:
            question = item["question"]
            result = done.get(question)
            if result is None:
                result = self.ask_and_judge(tenant, question)
                if "error" not in result:
                    done[question] = result
                    saved.write_text(json.dumps(done, indent=2), encoding="utf-8")
                time.sleep(PAUSE)
            self.stdout.write(f"\n[{item['kind']}] {question}")
            for name, value in result.items():
                self.stdout.write(f"  {name}: {value}")

        scored = [done[item["question"]] for item in items if item["question"] in done]
        not_found = sum(r["reply"] == DONT_KNOW for r in scored)
        self.stdout.write(f"\nScored: {len(scored)} of {len(items)}")
        self.stdout.write(f"Said it could not find it: {not_found}")
        self.stdout.write(f"Made nothing up: {sum(r['passed'] for r in scored)}")
        if len(scored) < len(items):
            self.stdout.write("The rest failed. Run this again to continue.")

    def ask_and_judge(self, tenant: Tenant, question: str) -> dict:
        result = {}
        try:
            state = graph.invoke({"tenant": tenant, "question": question})
            result["reply"] = state["answer"]
            if state["answer"] == DONT_KNOW:  # a fixed sentence, so there is nothing to judge
                return result | {"passed": True}
            context = [f"{chunk.article.title}\n{chunk.text}" for chunk in state["chunks"]]
            passed, reason = judge.judge_unanswerable(question, state["answer"], context)
            return result | {"passed": passed, "reason": reason}
        except Exception as error:  # one failed question must not lose the other results
            return result | {"error": f"{type(error).__name__}: {str(error)[:200]}"}
