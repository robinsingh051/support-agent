from django.core.management.base import BaseCommand

from knowledge.ingestion import ingest_article
from knowledge.models import Article, Tenant
from knowledge.wixqa import load_articles


class Command(BaseCommand):
    help = "Load Wix help articles into the knowledge base. Safe to stop and run again."

    def add_arguments(self, parser):
        parser.add_argument("--articles", type=int, help="how many to load (default: all 6,221)")

    def handle(self, *args, articles, **options):
        tenant, _ = Tenant.objects.get_or_create(slug="wix")
        rows = load_articles(articles)
        for done, row in enumerate(rows, start=1):
            ingest_article(tenant, row["id"], row["title"], row["url"], row["contents"])
            if done % 100 == 0 or done == len(rows):
                self.stdout.write(f"{done}/{len(rows)}")
        self.stdout.write(f"{Article.objects.filter(tenant=tenant).count()} articles loaded")
