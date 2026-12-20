from django.urls import path

from ofz_desk.views import (
    CurveAnalyticsView,
    CurveHistoryApiView,
    DashboardView,
    ManageCbrMeetingApiView,
    OfzLoginView,
    RecalculateRhetoricApiView,
    RenderTimelapseVideoApiView,
    RunCycleNowView,
    SyncCbrReleasesApiView,
    UpdateConfigView,
)

urlpatterns = [
    path("", DashboardView.as_view(), name="ofz_dashboard"),
    path("login/", OfzLoginView.as_view(), name="ofz_login"),
    path("config/update/", UpdateConfigView.as_view(), name="ofz_update_config"),
    path("cycle/run/", RunCycleNowView.as_view(), name="ofz_run_cycle"),
    path("analytics/", CurveAnalyticsView.as_view(), name="ofz_analytics"),
    path("api/curve-history/", CurveHistoryApiView.as_view(), name="ofz_curve_history_api"),
    path("api/sync-releases/", SyncCbrReleasesApiView.as_view(), name="ofz_sync_releases_api"),
    path("api/recalc-rhetoric/", RecalculateRhetoricApiView.as_view(), name="ofz_recalc_rhetoric_api"),
    path("api/manage-meeting/", ManageCbrMeetingApiView.as_view(), name="ofz_manage_meeting_api"),
    path("api/render-video/", RenderTimelapseVideoApiView.as_view(), name="ofz_render_video_api")
]
