"""Render the prediction overlay figure from frozen CO2 forecasts."""
from _figbase import draw, setup_style, PALETTE, save_fig
setup_style()
draw('prediction_overlay')
