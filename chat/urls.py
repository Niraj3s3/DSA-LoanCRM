from django.urls import path
from .views import chat_api, chat_page

urlpatterns = [
    path("", chat_page, name="chat"),
    path("chat-api/", chat_api, name="chat_api"),
]
