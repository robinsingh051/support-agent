from statistics import mean

from django.core.management.base import BaseCommand

from knowledge.metrics import recall_at, reciprocal_rank
from knowledge.models import Article, Tenant
from knowledge.search import RETRIEVERS, search
from knowledge.wixqa import load_questions


class Command(BaseCommand):
    help = "Measure how often each kind of search finds the correct article."

    def add_arguments(self, parser):
        parser.add_argument(
            "--questions", default="simulated", choices=["simulated", "expertwritten"]
        )

    def handle(self, *args, questions, **options):
        tenant = Tenant.objects.get(slug="wix")
        items = load_questions(questions)
        self.stdout.write(f"{len(items)} {questions} questions, {Article.objects.count()} articles")
        self.stdout.write(f"{'':10}{'Recall@1':>10}{'Recall@5':>10}{'Recall@10':>11}{'MRR@10':>9}")
        for name in RETRIEVERS:
            rows = []
            for item in items:
                chunks = search(tenant, item["question"], k=30, method=name)
                # Several chunks can come from one article, so keep each article once, in order.
                found = list(dict.fromkeys(chunk.article.external_id for chunk in chunks))[:10]
                rows.append((found, item["article_ids"]))
            recall = [mean(recall_at(k, *row) for row in rows) for k in (1, 5, 10)]
            mrr = mean(reciprocal_rank(*row) for row in rows)
            self.stdout.write(
                f"{name:10}{recall[0]:10.3f}{recall[1]:10.3f}{recall[2]:11.3f}{mrr:9.3f}"
            )
