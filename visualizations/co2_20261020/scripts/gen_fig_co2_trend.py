"""Render the co2 trend figure from frozen CO2 forecasts."""
from _figbase import draw, setup_style, PALETTE, save_fig
setup_style()
draw('co2_trend')
