from django.urls import path

from knowledge.views import ask, home

urlpatterns = [
    path("", home, name="home"),
    path("ask/", ask, name="ask"),
]
