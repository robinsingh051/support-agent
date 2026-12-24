import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
application = get_wsgi_application()

# Load the search model now (about 10 seconds), so the first visitor does not wait for it.
from knowledge.store import get_store  # noqa: E402

get_store().embeddings.embed_query("warm up")
