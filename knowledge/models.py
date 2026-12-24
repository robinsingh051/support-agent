import uuid

from django.db import models


class Tenant(models.Model):
    """A company using the assistant."""

    slug = models.SlugField(unique=True)

    def __str__(self):
        return self.slug


class Article(models.Model):
    tenant = models.ForeignKey(Tenant, on_delete=models.CASCADE, related_name="articles")
    external_id = models.CharField(max_length=100)  # the article's id in the help centre
    title = models.CharField(max_length=500)
    url = models.URLField(max_length=500)
    content_hash = models.CharField(max_length=64)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["tenant", "external_id"], name="uniq_article")
        ]

    def __str__(self):
        return self.title


class Chunk(models.Model):
    """A piece of an article. Its vector is in Chroma, under the same id."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    article = models.ForeignKey(Article, on_delete=models.CASCADE, related_name="chunks")
    position = models.PositiveIntegerField()
    text = models.TextField()

    def with_title(self) -> str:
        """Later chunks of an article do not say what it is about, so search needs the title."""
        return self.text if self.position == 0 else f"{self.article.title}\n{self.text}"
