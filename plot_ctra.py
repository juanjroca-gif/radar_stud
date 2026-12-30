import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("tracking_results.csv")

fig, ax = plt.subplots(5, 1, figsize=(12, 16))

# Vehicle trajectory
ax[0].plot(df.true_x, df.true_y, label="Ground truth")
ax[0].scatter(df.meas_x, df.meas_y,
              s=5, alpha=0.3, label="Radar")
ax[0].plot(df.est_x, df.est_y, label="EKF")
ax[0].set_xlabel("X [m]")
ax[0].set_ylabel("Y [m]")
ax[0].axis("equal")

# Speed
ax[1].plot(df.time, df.true_speed, label="True")
ax[1].plot(df.time, df.est_speed, label="Estimated")
ax[1].set_ylabel("Speed [m/s]")

# Heading
ax[2].plot(df.time,
           np.rad2deg(df.true_heading),
           label="True")
ax[2].plot(df.time,
           np.rad2deg(df.est_heading),
           label="Estimated")
ax[2].set_ylabel("Heading [deg]")

# Yaw rate
ax[3].plot(df.time, df.true_yaw_rate, label="True")
ax[3].plot(df.time, df.est_yaw_rate, label="Estimated")
ax[3].set_ylabel("Yaw rate [rad/s]")

# Acceleration
ax[4].plot(df.time, df.true_acceleration, label="True")
ax[4].plot(df.time, df.est_acceleration, label="Estimated")
ax[4].set_ylabel("Acceleration [m/s²]")
ax[4].set_xlabel("Time [s]")

for axis in ax:
    axis.grid()
    axis.legend()

plt.tight_layout()
plt.show()

# Calculate state estimation RMSE
for state in ["x", "y", "vx", "vy", "speed",
              "heading", "yaw_rate", "acceleration"]:

    error = df[f"true_{state}"] - df[f"est_{state}"]

    if state == "heading":
        error = np.arctan2(np.sin(error), np.cos(error))

    rmse = np.sqrt(np.mean(error**2))

    print(f"{state:15s} RMSE: {rmse:.6f}")