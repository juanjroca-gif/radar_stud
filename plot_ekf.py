import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("tracking_results.csv")

accepted = df["accepted"] == 1
rejected = ~accepted

fig, ax = plt.subplots(
    4, 1,
    figsize=(12, 12),
    sharex=True
)

# Range innovation
ax[0].plot(df.time, df.innovation_r)
ax[0].set_ylabel("Range residual [m]")
ax[0].grid()

# Azimuth innovation
ax[1].plot(
    df.time,
    np.rad2deg(df.innovation_az)
)
ax[1].set_ylabel("Azimuth residual [deg]")
ax[1].grid()

# Doppler innovation
ax[2].plot(df.time, df.innovation_vr)
ax[2].set_ylabel("Doppler residual [m/s]")
ax[2].grid()

# Normalized innovation squared
ax[3].plot(
    df.time,
    df.nis,
    label="NIS"
)

ax[3].axhline(
    7.815,
    linestyle="--",
    color="red",
    label="95% gate"
)

ax[3].scatter(
    df.time[rejected],
    df.nis[rejected],
    color="red",
    label="Rejected"
)

ax[3].set_yscale("symlog")
ax[3].set_ylabel("NIS")
ax[3].set_xlabel("Time [s]")
ax[3].legend()
ax[3].grid()

plt.tight_layout()
plt.show()

print("Mean NIS:", df.nis.mean())
print("Accepted:", accepted.sum())
print("Rejected:", rejected.sum())

rmse_x = np.sqrt(
    np.mean((df.true_x - df.est_x)**2)
)

rmse_y = np.sqrt(
    np.mean((df.true_y - df.est_y)**2)
)

rmse_vx = np.sqrt(
    np.mean((df.true_vx - df.est_vx)**2)
)

rmse_vy = np.sqrt(
    np.mean((df.true_vy - df.est_vy)**2)
)

print("RMSE X:", rmse_x)
print("RMSE Y:", rmse_y)
print("RMSE Vx:", rmse_vx)
print("RMSE Vy:", rmse_vy)