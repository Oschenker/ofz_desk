from django.urls import path

from ofz_desk.views import (
    DashboardView,
    OfzLoginView,
    RunCycleNowView,
    UpdateConfigView,
)

urlpatterns = [
    path("", DashboardView.as_view(), name="ofz_dashboard"),
    path("login/", OfzLoginView.as_view(), name="ofz_login"),
    path("config/update/", UpdateConfigView.as_view(), name="ofz_update_config"),
    path("cycle/run/", RunCycleNowView.as_view(), name="ofz_run_cycle"),
]
