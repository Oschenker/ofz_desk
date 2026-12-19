from django.urls import path

from ofz_desk.views import DashboardView, RunCycleNowView, UpdateConfigView

urlpatterns = [
    path("", DashboardView.as_view(), name="ofz_dashboard"),
    path("config/update/", UpdateConfigView.as_view(), name="ofz_update_config"),
    path("cycle/run/", RunCycleNowView.as_view(), name="ofz_run_cycle"),
]
