# variables.py
import cmocean as cmo
import matplotlib.cm as cm

# Dictionary of variables
variable_dict = {
    "PSAL": {"label": "Practical salinity", "units": "PSU", "colormap": cmo.cm.haline},
    "TEMP": {"label": "Temperature", "units": "°C", "colormap": cmo.cm.thermal},
    "THETA": {"label": "Potential temperature", "units": "°C", "colormap": cmo.cm.thermal},
    "SIGMA_T": {"label": "Sigma-t", "units": "kg m⁻³", "colormap": cmo.cm.dense},
    "SIGMA_1": {"label": "Sigma-1", "units": "kg m⁻³", "colormap": cmo.cm.dense},
    "DENSITY": {"label": "Density", "units": "kg m⁻³", "colormap": cmo.cm.dense},
    "SIGTHETA": {"label": "Potential density (σθ)", "units": "kg m⁻³", "colormap": cmo.cm.dense},
    "PRES": {"label": "Pressure", "units": "dbar", "colormap": cmo.cm.deep},
    "DEPTH": {"label": "Depth", "units": "m", "colormap": cmo.cm.deep}
}
