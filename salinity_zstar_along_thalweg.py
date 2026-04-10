import matplotlib
matplotlib.use('Agg')
import pandas as pd 
import numpy as np 
from matplotlib import pylab as pl
import xarray as xr
import os
import matplotlib.dates as mdates
import datetime
import netCDF4 as nc
import matplotlib.pyplot as plt
from pyproj import Geod
from scipy.spatial import cKDTree
from datetime import datetime, timedelta
import imageio

def load_pointshy_unsoutput(pathnameshy):

    # Load nos and ous datasets
    df_nos = xr.open_dataset(f"{pathnameshy}/po_chunk_dd001_19_nos.nc")
    df_ous = xr.open_dataset(f"{pathnameshy}/po_chunk_dd001_19_ous.nc")
    return df_nos, df_ous


branch = 'PodiGoro'
# branch = 'Podidritta'
exp = '2022'  

if branch == 'PodiGoro':
    pathnameETICOfile = '/work/cmcc/lw12924/po_estuary_exp/simulation_No_land/sea_over_land_off/plot_shy_output_json/analysis/no_otps/with_other_rivers/2022/plots/scripts/swi_script/new_procedure/shpar1_thpar1_lev_min_max_only_on_po_river/ETICO/output/goro/thalweg_GORO.csv.3' #
    df_ETICO = pd.read_csv(pathnameETICOfile,names=["Latitude", "Longitude", "Depth"], skiprows=1)
elif branch == 'Podidritta':
    pathnameETICOfile = '/work/cmcc/lw12924/po_estuary_exp/simulation_No_land/sea_over_land_off/plot_shy_output_json/analysis/no_otps/with_other_rivers/2022/plots/scripts/swi_script/new_procedure/shpar1_thpar1_lev_min_max_only_on_po_river/ETICO/output/dritta/thalweg_DRITTA.csv.3'
    df_ETICO = pd.read_csv(pathnameETICOfile,names=["Latitude", "Longitude", "Depth"], skiprows=1)

######
pathnameshy = '/work/cmcc/lw12924/po_estuary_exp/simulation_No_land/sea_over_land_off/chunk_chain_proc/analysis/with_other_rivers/2022/shpar1_thpar1_lev_min_max_only_on_po/output/unstructured/'
df_nos, df_ous = load_pointshy_unsoutput(pathnameshy)
levels = df_nos["level"].values  # nominal z-levels (positive downward)
sal = df_nos["salinity"].values   # (time, node, level)
depth_at_node = df_nos["total_depth"].values   #(node,) bathymetry at each node
lats = df_nos["latitude"].values  # (node,)
lons = df_nos["longitude"].values # (node,)
eta = df_ous["water_level"].values # (time, node)
ntime, nnodes, nlev = sal.shape

output_frames_dir = "salinity_frames" # setup for frame export
os.makedirs(output_frames_dir, exist_ok=True)
frame_counter = 0

EXPERIMENT_START_TIME = np.datetime64('2022-06-01T13:00:00') # starting time of your entire experiment

zstar = np.full((ntime, nnodes, nlev), np.nan)
for tt in range(ntime):
   
    is_true_start = (df_nos.time.values[tt] == EXPERIMENT_START_TIME)   # Check if the current time step is the real start of the whole experiment

    for i in range(nnodes):
        H = depth_at_node[i]
        
        if is_true_start:
            #### ONLY initialize to levels at the very beginning of the experiment
            if i == 0:
                print(f"Initializing zstar at TRUE START: tt={tt}, time={df_nos.time.values[tt]}")
            ####

            zstar[tt, i, :] = levels
            zstar[tt, i, :] = np.minimum(zstar[tt, i, :], H)
        else:
            # Otherwise use SHYFEM z* stretching for all other time
            eta_t = eta[tt, i]
            zstar[tt, i, 0] = -eta_t
            for j in range(1, nlev):
                if sal[tt, i, j] <= 0:
                    zstar[tt, i, j:] = H
                    break
                dz0 = levels[j] - levels[j-1]
                zstar[tt, i, j] = zstar[tt, i, j-1] + ((H + eta_t)/H) * dz0
            zstar[tt, i, :] = np.minimum(zstar[tt, i, :], H)

start_day = datetime(2022, 7, 20)
end_day   = datetime(2022, 7, 28)
# daily loop
current_day = start_day

while current_day <= end_day:

    day_str = current_day.strftime("%Y-%m-%d")
    print(f"\n=== Processing day {day_str} ===")
    sal_day = df_nos['salinity'].sel(time=slice(f"{day_str} 00:00", f"{day_str} 23:00")) # Select all hours of a day
    times = sal_day.time.values
    assert len(times) > 0, f"ERROR: No data for {day_str}"

    # horiz interpo to transect
    tree = cKDTree(np.column_stack([lons, lats]))
    _, nearest_node = tree.query(
        np.column_stack([df_ETICO['Longitude'], df_ETICO['Latitude']])
    )
    df_ETICO['node'] = nearest_node    
    geod = Geod(ellps="WGS84") # Compute cumulative distance
    distances = [0]
    for i in range(1, len(df_ETICO)):
        lon1, lat1 = df_ETICO.loc[i-1, ['Longitude', 'Latitude']]
        lon2, lat2 = df_ETICO.loc[i,   ['Longitude', 'Latitude']]
        _, _, d = geod.inv(lon1, lat1, lon2, lat2)
        distances.append(distances[-1] + d)
    df_ETICO['Distance_km'] = distances
    df_ETICO['Distance_km'] = np.array(distances) / 1000.0

    order = np.argsort(df_ETICO['Distance_km'].values) # Order transect
    nodes_transect = df_ETICO['node'].values[order]
    dist_transect  = np.array(df_ETICO['Distance_km'].values)[order]

    etico_depths   = df_ETICO['Depth'].values[order] ## ETICO as bottom
    depth_transect = depth_at_node[nodes_transect]
    etico_depths_clipped = depth_at_node[nodes_transect]   
    # hourly loop 
    for h in range(len(times)):
        hour_str = pd.to_datetime(times[h]).strftime("%Y-%m-%d %H:%M")
        sal_hour = sal_day.isel(time=h).values # extract hourly salinity
        sal_section = sal_hour[nodes_transect, :].T   # (level, node)        
        depth_mask = levels[:, None] > etico_depths_clipped[None, :] # mask salinity below ETICO depth
        depth_mask[0, :] = False # protect surface layer from masking
        S_plot_masked = np.where(depth_mask, np.nan, sal_section)
        
        # Use the global index from df_nos to ensure z-star coordinates are aligned for the whole chunk
        global_tt = df_nos.time.to_index().get_loc(times[h])
        z_hour = zstar[global_tt, nodes_transect, :].T # hourly z-star
        
        valid = np.isfinite(z_hour) # validity mask
        Z_plot = np.where(valid, z_hour, np.nan)
        S_plot_clip = np.where(valid, S_plot_masked, np.nan)
       
        valid_cols = ~np.all(np.isnan(Z_plot), axis=0)  # remove empty column
        if not np.any(valid_cols):
            print("    Skipping hour: no valid Z columns")
            continue
        dist_transect_clean = dist_transect[valid_cols]
        Z_clean = Z_plot[:, valid_cols]
        S_clean = S_plot_clip[:, valid_cols]

        bottom_mask = levels[:, None] > etico_depths_clipped[valid_cols][None, :] # mask salinity below ETICO depth
        bottom_mask[0, :] = False # protect surface layer
        S_clean = np.where(bottom_mask, np.nan, S_clean)
        
        X = np.tile(dist_transect_clean, (Z_clean.shape[0], 1)) # build X grid

        ### plot
        fig, ax = plt.subplots(figsize=(18, 11))
        c = ax.pcolormesh(X, Z_clean, S_clean, cmap='turbo', shading='auto')
        c.set_clim(vmin=0, vmax=35)
        SALINITY_LEVELS = [0, 0.5, 1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 35]
        cs = ax.contour(X, Z_clean, S_clean, levels=SALINITY_LEVELS, colors='black', linewidths=0.8)
        ax.set_xlim(dist_transect_clean.min(), dist_transect_clean.max())

        ax.clabel(cs, inline=True, fontsize=10)

        Y_MIN = 0     # surface
        Y_MAX = 10.5      # deepest depth goro
        # Y_MAX = 12.5  # deepest depth dritta
        ymax = np.nanmax(Z_clean)

        ax.set_ylim(-1, Y_MAX) 
        ax.invert_yaxis()
        # Build tick positions from -1 to max depth
        ytick_positions = np.arange(-1, Y_MAX+ 0.5, 1)
        ytick_labels = []
        for pos in ytick_positions:
            if pos == -1:
                ytick_labels.append("+1")     # above surface
            elif pos == 0:
                ytick_labels.append("0")      # surface
            else:
                ytick_labels.append(f"{-pos:.0f}")   # -1, -2, -3, ...
        ax.set_yticks(ytick_positions)
        ax.set_yticklabels(ytick_labels)

        ax.axvline(x=36.6, color='red', linewidth=5, linestyle='--') # vertical line on max swi
        ax.text(36.6, ax.get_ylim()[0], "36.6 km", color='blue', fontsize=18, fontweight='bold', ha='center', va='bottom')
        ax.invert_xaxis()
        ax.set_xlabel("DISTANCE (km)", fontsize=16, fontweight='bold')
        ax.set_ylabel("DEPTH (m)", fontsize=16, fontweight='bold')

        ax.tick_params(axis='both', labelsize=14) # bold tick labels
        for label in ax.get_xticklabels() + ax.get_yticklabels():
           label.set_fontweight('bold')

        ax.set_title(f"SALINITY PROFILE PO DI GORO (HOURLY) — {hour_str}", fontsize=22, fontweight='bold')
        # ax.set_title(f"SALINITY PROFILE PO DI DRITTA (HOURLY) — {hour_str}", fontsize=22, fontweight='bold')
        cb = fig.colorbar(c, ax=ax, extend = 'both')
        cb.set_label("SALINITY [PSU]", fontsize=16, fontweight='bold')
        output_frames_dir = f"../figures/profile_salt_temp_goro_dritta/{branch}/hours/"  # save plots
        frame_name = f"GORO_frame_{frame_counter:05d}.png"        
        plt.savefig(os.path.join(output_frames_dir, frame_name), dpi=300)
        plt.close(fig)
        frame_counter += 1
    current_day += timedelta(days=1) #next day

frames_dir = f"../figures/profile_salt_temp_goro_dritta/{branch}/hours/"  # save in mp4 format
output_video = f"../figures/profile_salt_temp_goro_dritta/{branch}/hours/2022_{branch}_animation.mp4"
frames = sorted([f for f in os.listdir(frames_dir) if f.endswith(".png")])

with imageio.get_writer(output_video, fps=1) as writer:
    for f in frames:
        img = imageio.imread(os.path.join(frames_dir, f))
        writer.append_data(img)
print("Video saved:", output_video)

