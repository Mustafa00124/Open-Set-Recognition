"""Home page sidebar router."""

from dashboard.pages.Home import config_panel


def render(ctx):
    config_panel.render(ctx)
