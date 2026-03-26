import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from cmocean import cm as cmo
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
from matplotlib.dates import DateFormatter
from scipy import stats
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import matplotlib.cm as cm
from scipy.interpolate import interp1d
import matplotlib.ticker as mticker
from pycnmix import utilities

dir = os.path.dirname(os.path.realpath(__file__))
plotting_style = f"{dir}/plotting.mplstyle"

def plot_section(ds, vars=['PSAL', 'TEMP', 'DENSITY'], v_res=2, start=None, end=None, mld_df = None, levels=None, ax = None, log_scale = False):
    """
    Plots a section of the dataset with PROFILE_NUMBER on the x-axis, DEPTH on the y-axis,
    and mean TIME per profile as secondary x-axis (automatically spaced).

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with at least PROFILE_NUMBER, TIME, DEPTH, and target variables.
    vars : str or list of str
        Variables to visualize. If a single variable is provided, it will be converted to a list.
    v_res : float
        Vertical resolution (DEPTH binning).
    start : int or None
        Start PROFILE_NUMBER (inclusive).
    end : int or None
        End PROFILE_NUMBER (inclusive).
    mld_df : pd.DataFrame
        MLD as a pandas Dataframe, which is the result of the MLD calculation compute_mld(). The dataframe should contain the profile number, MLD and the mean time profile.
    levels : None, bool, or list/array
        - None (default): continuous colormap (pcolormesh).
        - True: use 10 equally spaced discrete levels (rounded to 1 decimal).
        - list/array of floats: use exactly these levels (non-uniform spacing honored).
    log_scale : bool
        If True, use logarithmic scale for color mapping.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : list of matplotlib.axes.Axes

    Notes
    -----
    Original Author: Till Moritz
    """
    if not isinstance(vars, list):
        vars = [vars]

    if start is not None or end is not None:
        if start is None:
            start = ds.PROFILE_NUMBER.min().values
        if end is None:
            end = ds.PROFILE_NUMBER.max().values

        mask = (ds.PROFILE_NUMBER >= start) & (ds.PROFILE_NUMBER <= end)

        dim = list(ds.dims.keys())[0]
        if dim == 'N_MEASUREMENTS':
            ds = ds.sel(N_MEASUREMENTS=mask)
        elif dim == 'TIME':
            ds = ds.sel(TIME=mask)

        if mld_df is not None:
            mld_df = mld_df[(mld_df['PROFILE_NUMBER'] >= start) & (mld_df['PROFILE_NUMBER'] <= end)]

    with plt.style.context(plotting_style):
        num_vars = len(vars)

        # --- Handle provided axes ---
        if ax is not None:
            # Ensure ax is iterable
            if not isinstance(ax, (list, np.ndarray)):
                ax = [ax]
            if len(ax) != num_vars:
                raise ValueError(f"Number of provided axes ({len(ax)}) does not match number of variables ({num_vars}).")
            fig = ax[0].get_figure()
        else:
            # Create new figure and axes if none provided
            fig, ax = plt.subplots(
                num_vars, 1,
                figsize=(15, 5 * num_vars),
                sharex=True,
                gridspec_kw={'height_ratios': [8] * num_vars}
            )
            if num_vars == 1:
                ax = [ax]

        images = []


        x_plot = ds['PROFILE_NUMBER'].values

        has_density_plot = any(utilities.get_colormap(var) == cmo.dense for var in vars)

        # Compute mean time per profile
        df_time = ds[['TIME', 'PROFILE_NUMBER']].to_dataframe().dropna()
        if df_time.index.name == 'TIME':
            df_time = df_time.reset_index()
        mean_times = df_time.groupby('PROFILE_NUMBER')['TIME'].mean()

        for i, var in enumerate(vars):
            if var not in ds:
                raise ValueError(f'Variable "{var}" not found in dataset.')

            values = ds[var].values
            depth = ds['DEPTH'].values

            p = 1
            z = v_res

            varG, profG, depthG = utilities.construct_2dgrid(x_plot, depth, values, p, z, x_bin_center=False)

            cmap = utilities.get_colormap(var)

            vmin = np.nanpercentile(values, 0.5)
            vmax = np.nanpercentile(values, 99.5)

            # --- Levels handling and validation ---
            levs = None
            if isinstance(levels, (list, np.ndarray)):
                levs = np.asarray(levels, dtype=float)
                levs = np.unique(np.sort(levs))   # sort & remove duplicates
                if levs.size < 2:
                    raise ValueError("levels must contain at least two distinct values.")
            elif levels is True:
                # 10 evenly spaced rounded levels (one decimal)
                if np.isfinite(vmin) and np.isfinite(vmax) and (vmax > vmin):
                    if log_scale == True:
                        levs = np.linspace(np.log10(vmin), np.log10(vmax), 10)
                        levs = 10 ** np.round(levs, 2)  # round in log space
                    else:
                        levs = np.round(np.linspace(vmin, vmax, 10), 2)
                        levs = np.unique(levs)
                    if levs.size < 2:
                        # fallback if rounding collapsed values
                        levs = np.array([vmin, vmax])
                else:
                    levs = None
            else:
                levs = None

            # --- Plot either discrete contourf (levels) or continuous pcolormesh ---
            if levs is not None:
                # contourf will use levs as numeric boundaries; do not use BoundaryNorm
                cf = ax[i].contourf(profG, depthG, varG, levels=levs, cmap=cmap, extend="both")
                # optional contour lines
                #ax[i].contour(profG, depthG, varG, levels=levs, colors="k", linewidths=0.3, alpha=0.5)
                mappable = cf
            else:
                if log_scale:
                    im = ax[i].pcolormesh(profG, depthG, varG, cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax))
                else:
                    im = ax[i].pcolormesh(profG, depthG, varG, cmap=cmap, vmin=vmin, vmax=vmax)
                mappable = im

            if mld_df is not None:
                if (has_density_plot and cmap == cmo.dense) or (not has_density_plot and i == 0):
                    ax[i].plot(mld_df['PROFILE_NUMBER'], mld_df['MLD'], color='black', marker='o', linewidth=0.5,
                            label='Mixed Layer Depth', markersize=2)
                    #ax[i].legend(loc='lower right', fontsize=8)

            unit = utilities.get_unit(ds, var)
            label = utilities.get_label(var)

            total_profiles = x_plot[-1] - x_plot[0]
            ax[i].invert_yaxis()
            ax[i].set_ylabel('Depth (m)')
            ax[i].grid(True)
            ax[i].set_title(f'Section plot of {label}')
            ax[i].set_xlim(np.min(x_plot)-total_profiles/50, np.max(x_plot)+total_profiles/50)


            # --- Colorbar: make spacing proportional when levs provided ---
            if levs is not None:
                # Provide boundaries=levs and spacing='proportional' so lengths reflect actual numeric gaps
                cbar = plt.colorbar(mappable, ax=ax[i], pad=0.03, boundaries=levs, spacing='proportional')
                # ticks at the boundary levels (format nicely with 1 decimal)
                cbar.set_ticks(levs)
                cbar.set_ticklabels([f"{l:.2f}" for l in levs])
            else:
                if log_scale:
                    cbar = plt.colorbar(mappable, ax=ax[i], pad=0.03)
                    cbar.ax.set_yscale('log')
                else:
                    cbar = plt.colorbar(mappable, ax=ax[i], pad=0.03)
            cbar.set_label(f'{label} [{unit}]', labelpad=20, rotation=270)

        # Main x-axis: profile numbers
        ax[-1].set_xlabel('Profile Number')

        # Get mean time per profile (datetime) and profile numbers
        times = pd.to_datetime(mean_times)
        profiles = mean_times.index.values
        time_nums = mdates.date2num(times)  # matplotlib float format for dates

        # Build interpolators
        to_time = interp1d(profiles, time_nums, bounds_error=False, fill_value="extrapolate")
        to_profile = interp1d(time_nums, profiles, bounds_error=False, fill_value="extrapolate")

        # Create a transform that maps profile numbers → time for the secondary x-axis
        def forward(x):
            return to_time(x)

        def inverse(x):
            return to_profile(x)

        # Create the secondary axis (top), linked to the bottom profile axis
        time_ax = ax[-1].secondary_xaxis("bottom", functions=(forward, inverse))
        #time_ax.set_xlabel("Mean Time per Profile")
        time_ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        time_delta = time_nums[-1] - time_nums[0]
        if time_delta < 5:
            time_ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
        else:
            time_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

        time_ax.spines['bottom'].set_position(('outward', 40))
        time_ax.tick_params(rotation=35)

    #plt.tight_layout()
    #plt.show()

    return fig, ax
