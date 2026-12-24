from django.core.management.base import BaseCommand, CommandError
from google.genai.errors import APIError
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from knowledge.assistant import answer_question
from knowledge.models import Tenant


class Command(BaseCommand):
    help = "Ask the support assistant a question."

    def add_arguments(self, parser):
        parser.add_argument("question")

    def handle(self, *args, question, **options):
        try:
            answer, sources = answer_question(Tenant.objects.get(slug="wix"), question)
        except (APIError, ChatGoogleGenerativeAIError) as error:
            raise CommandError(
                f"Gemini did not answer: {str(error)[:200]}\n"
                "Try again later, or set another GEMINI_MODEL in .env."
            ) from error
        self.stdout.write(answer)
        for article in sources:
            self.stdout.write(f"  Source: {article.title}\n          {article.url}")
