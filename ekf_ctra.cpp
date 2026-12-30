
// Eigen is commonly installed in /usr/include/eigen3, but CMake/ROS may
// add that directory to the include path. Support both layouts.
#if __has_include(<Eigen/Dense>)
#include <Eigen/Dense>
#elif __has_include(<eigen3/Eigen/Dense>)
#include <eigen3/Eigen/Dense>
#else
#error                                                                         \
    "Eigen/Dense not found. Install Eigen3 or add its include directory to the compiler include path."
#endif
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;

using Mat2 = Eigen::Matrix2d;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;
using Mat5 = Eigen::Matrix<double, 5, 5>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

using Mat42 = Eigen::Matrix<double, 4, 2>;
using Mat34 = Eigen::Matrix<double, 3, 4>;
using Mat43 = Eigen::Matrix<double, 4, 3>;
using Mat62 = Eigen::Matrix<double, 6, 2>;
using Mat36 = Eigen::Matrix<double, 3, 6>;
using Mat63 = Eigen::Matrix<double, 6, 3>;

constexpr double PI = 3.14159265358979323846;

// Class implementing a simple Extended Kalman Filter for radar tracking
// Cartesian state: [px, py, v, psi, psi_dot, v_dot]
// Radar measurement: [range, azimuth, range_rate]
// Assumes constant turn and acceleration model and nonlinear radar measurement
// Joseph form for covariance update to ensure numerical stability Includes
// measurement gating based on Mahalanobis distance Includes diagnostic outputs:
// last innovation, last gain, last NIS Includes initialization from first radar
// measurement Includes prediction step with process noise based on acceleration
// standard deviation Includes update step with radar measurement and
// measurement noise covariance Includes handling of invalid inputs and
// numerical issues Includes simulation of a target with acceleration and false
// measurements Outputs tracking results to CSV file for visualization and
// analysis Uses Eigen library for linear algebra and random number generation
// for noise simulation

class RadarKalmanFilter {
public:
  // Cartesian state:
  // [px, py, v, psi, psi_dot, v_dot]
  Vec6 x = Vec6::Zero();

  // State covariance
  Mat6 P = Mat6::Identity();

  double sigma_acceleration = 2.0;
  double sigma_jerk = 2.0;
  double sigma_yaw_acceleration = 0.5;
  Mat2 Qn;

  // Diagnostic values
  double last_nis = 0.0;
  Vec3 last_innovation = Vec3::Zero();
  Mat63 last_gain = Mat63::Zero();
  Mat6 F_error = Mat6::Zero();

  // ----------------------------------------
  // Nonlinear radar measurement function
  // Cartesian state -> radar measurement
  // ----------------------------------------
  // -- -- -- -- -- -- -- -- -- -- -- -- -- -- -

  Vec6 stateTransition(const Vec6 &state, const double dt) {
    const double px = state(0);
    const double py = state(1);
    const double v = state(2);
    const double psi = state(3);
    const double w = state(4);
    const double a = state(5);

    const double psi_new = psi + w * dt;
    const double v_new = v + a * dt;

    double dx;
    double dy;

    // nonzero turn rate
    if (std::abs(w * dt) > 1e-3) {
      dx = (v_new * std::sin(psi_new) - v * std::sin(psi)) / w +
           a * (std::cos(psi_new) - std::cos(psi)) / (w * w);

      dy = (v * std::cos(psi) - v_new * std::cos(psi_new)) / w +
           a * (std::sin(psi_new) - std::sin(psi)) / (w * w);
    } else {
      // Small-angle expansion
      const double t2 = dt * dt;
      const double t3 = t2 * dt;
      const double t4 = t3 * dt;

      const double A = v * dt + 0.5 * a * t2;

      const double B = w * (0.5 * v * t2 + a * t3 / 3.0);

      const double C = w * w * (v * t3 / 6.0 + a * t4 / 8.0);

      dx = (A - C) * std::cos(psi) - B * std::sin(psi);

      dy = (A - C) * std::sin(psi) + B * std::cos(psi);
    }

    Vec6 predicted;

    predicted << px + dx, py + dy, v_new,
        std::atan2(std::sin(psi_new), std::cos(psi_new)), w, a;

    return predicted;
  }
  static Vec3 measurementFunction(const Vec6 &state) {
    const double px = state(0);
    const double py = state(1);
    const double v = state(2);
    const double psi = state(3);

    const double r = std::hypot(px, py);

    if (r < 1e-6) {
      throw std::domain_error("Invalid radar range");
    }

    const double az = std::atan2(py, px);

    const double vr = v * std::cos(psi - az);

    Vec3 z;

    z << r, az, vr;

    return z;
  }

  // ----------------------------------------
  // Radar measurement Jacobian
  // ----------------------------------------

  Mat36 computeMeasurementJacobian(const Vec6 &state) {
    const double px = state(0);
    const double py = state(1);
    const double v = state(2);
    const double psi = state(3);

    const double r2 = px * px + py * py;
    const double r = std::sqrt(r2);
    const double c = std::cos(psi);
    const double s = std::sin(psi);
    const double r3 = r2 * r;
    const double b = px * c + py * s;
    const double a = -px * s + py * c;

    if (r < 1e-6) {
      throw std::domain_error("Invalid radar range");
    }

    Mat36 H = Mat36::Zero();
    // Range
    H(0, 0) = px / r;
    H(0, 1) = py / r;
    // Azimuth
    H(1, 0) = -py / r2;
    H(1, 1) = px / r2;
    // Radial Velocity
    H(2, 0) = v * c / r - v * b * px / r3;
    H(2, 1) = v * s / r - v * b * py / r3;
    H(2, 2) = b / r;
    H(2, 3) = v * (-px * s + py * c) / r;

    return H;
  }

  // ----------------------------------------
  // Radar measurement -> initial state
  // Assumes zero tangential velocity
  // ----------------------------------------

  static Vec6 PolarToCartesian(const Vec3 &z, const double accel,
                               const double psi, const double psi_dot) {
    const double r = z(0);
    const double az = z(1);
    const double vr = z(2);

    const double c = std::cos(az);
    const double s = std::sin(az);

    const double projection = std::cos(psi - az);

    double initial_speed = 0.0;

    if (std::abs(projection) > 0.1) {
      initial_speed = vr / projection;
    }

    Vec6 state;

    state << r * c, r * s, initial_speed, psi, psi_dot, accel;

    return state;
  }
  // ----------------------------------------
  // Initialize from radar measurement
  // ----------------------------------------

  void initialize(const Mat3 &R, const Vec3 &z, const double accel,
                  const double psi, const double psi_dot) {
    const double r = z(0);
    const double az = z(1);
    const double vr = z(2);
    x = PolarToCartesian(z, accel, psi, psi_dot);

    P.setZero();

    // Simplified initial covariance.
    // High uncertainty in velocity.
    P.diagonal() << .25, .25, 4.0, 0.3, 0.09, 4.0;
    // Convert radar measurement covariance to Cartesian for position
    /*
    calculate the initial Cartesian position covariance directly from the radar measurement covariance.
J=[ cos(theta) -r sin(theta)
  [ sin(theta)  r cos(theta)
Pxy =J Rpolar J^T
    */ 
    Mat2 J;
    J << std::cos(az), -r * std::sin(az), std::sin(az), r * std::cos(az);

    P.block<2, 2>(0, 0) = J * R.block<2, 2>(0, 0) * J.transpose();
    // Process noise covariance for acceleration and yaw acceleration
    Qn << sigma_jerk * sigma_jerk, 0.0, 0.0,
        sigma_yaw_acceleration * sigma_yaw_acceleration;
  }

  // ----------------------------------------
  // Constant-turning and acceleration prediction
  // ----------------------------------------
  Mat6 computeMotionJacobian(double dt) {
    const double v = x(2);
    const double psi = x(3);
    const double w = x(4);
    const double a = x(5);
    const double c = std::cos(psi);
    const double s = std::sin(psi);
    const double half_dt2 = 0.5 * dt * dt;

    Mat6 F = Mat6::Identity();
    // second-order Taylor approximation of the CTRA motion model.
    //  X position derivatives
    F(0, 2) = dt * c - half_dt2 * s * w;
    F(0, 3) = -v * dt * s - half_dt2 * (a * s + v * w * c);
    F(0, 4) = -half_dt2 * v * s;
    F(0, 5) = half_dt2 * c;
    // Y position derivatives
    F(1, 2) = dt * s + half_dt2 * c * w;
    F(1, 3) = v * dt * c + half_dt2 * (a * c - v * w * s);
    F(1, 4) = half_dt2 * v * c;
    F(1, 5) = half_dt2 * s;
    // Velocity derivative
    F(2, 5) = dt;

    // Heading derivative
    F(3, 4) = dt;
    return F;
  }

  Mat6 computeNumericalMotionJacobian(double dt) {
    constexpr double eps = 1e-5;

    Mat6 F;

    for (int i = 0; i < 6; ++i) {
      Vec6 plus = x;
      Vec6 minus = x;

      plus(i) += eps;
      minus(i) -= eps;

      Vec6 diff = stateTransition(plus, dt) - stateTransition(minus, dt);

      // Normalize heading difference
      diff(3) = std::atan2(std::sin(diff(3)), std::cos(diff(3)));

      F.col(i) = diff / (2.0 * eps);
    }

    return F;
  }

  void predict(double dt) {

    Mat62 G;

    Mat6 F; // Motion Jacobian
    double sixth_T3 = (1.0 / 6.0) * dt * dt * dt;
    double half_T2 = 0.5 * dt * dt;
    double v = x(2);
    double psi = x(3);

    G << sixth_T3 * std::cos(psi), -v * sixth_T3 * std::sin(psi),
        sixth_T3 * std::sin(psi), v * sixth_T3 * std::cos(psi), half_T2, 0.0,
        0.0, half_T2, 0.0, dt, dt, 0.0;

    const Mat6 Q = G * Qn * G.transpose();

    // Covariance prediction
    F = computeMotionJacobian(dt);

    const Mat6 F_numeric = computeNumericalMotionJacobian(dt);

    F_error = F - F_numeric;

    // State prediction
    x = stateTransition(x, dt);

    P = (F * P * F.transpose() + Q).eval();

    // Numerical symmetry
    P = (0.5 * (P + P.transpose())).eval();
  }

  // ----------------------------------------
  // EKF radar measurement update
  // ----------------------------------------

  bool update(const Vec3 &z, const Mat3 &R, double gate = 7.815) {
    last_nis = 0.0;
    last_innovation.setZero();
    last_gain.setZero();

    // 1. Validate input
    if (!x.allFinite() || !P.allFinite() || !z.allFinite() || !R.allFinite() ||
        z(0) <= 0.0 || std::hypot(x(0), x(1)) < 1e-6) {
      return false;
    }

    // 2. Nonlinear measurement prediction
    const Vec3 z_pred = measurementFunction(x);

    // 3. Measurement Jacobian
    const Mat36 H = computeMeasurementJacobian(x);

    // 4. Innovation
    Vec3 innovation = z - z_pred;

    // Normalize azimuth residual
    innovation(1) =
        std::atan2(std::sin(innovation(1)), std::cos(innovation(1)));

    last_innovation = innovation;

    // 5. Innovation covariance
    const Mat3 S = H * P * H.transpose() + R;

    // 6. Cholesky decomposition
    const Eigen::LLT<Mat3> solver(S);

    if (solver.info() != Eigen::Success) {
      return false;
    }

    // 7. Squared Mahalanobis distance
    const double d2 = innovation.dot(solver.solve(innovation));

    last_nis = d2;

    // Measurement gating
    if (!std::isfinite(d2) || d2 > gate) {
      return false;
    }

    // 8. Kalman gain
    const Mat63 PHt = P * H.transpose();

    const Mat63 K = solver.solve(PHt.transpose()).transpose();

    last_gain = K;

    // 9. State correction
    x += K * innovation;

    // Normalize heading
    x(3) = std::atan2(std::sin(x(3)), std::cos(x(3)));

    // 10. Joseph covariance update
    const Mat6 A = Mat6::Identity() - K * H;

    P = (A * P * A.transpose() + K * R * K.transpose()).eval();

    // 11. Numerical symmetry
    P = (0.5 * (P + P.transpose())).eval();

    return true;
  }
};

// --------------------------------------------
// Main simulation
// --------------------------------------------

int main() {
  RadarKalmanFilter kf;

  constexpr double dt = 0.1;

  // Radar measurement standard deviations
  constexpr double sigma_r = 0.5;
  constexpr double sigma_az = 1.0 * PI / 180.0;
  constexpr double sigma_vr = 0.2;

  std::mt19937 rng(42);
  std::normal_distribution<double> noise_r(0.0, sigma_r);
  std::normal_distribution<double> noise_az(0.0, sigma_az);
  std::normal_distribution<double> noise_vr(0.0, sigma_vr);

  // Radar measurement covariance
  Mat3 R = Mat3::Zero();

  R.diagonal() << sigma_r * sigma_r, sigma_az * sigma_az, sigma_vr * sigma_vr;

  // ----------------------------------------
  // Ground truth CTRA state
  // [px, py, v, psi, omega, a]
  // ----------------------------------------
  Vec6 true_state(10.0, 2.0, 5.0, 0.0, 0.0, 0.0);

  // Generate noisy radar measurement
  auto generateMeasurement = [&](const Vec6 &state) -> Vec3 {
    Vec3 z = RadarKalmanFilter::measurementFunction(state);
    z(0) += noise_r(rng);
    z(1) += noise_az(rng);
    z(2) += noise_vr(rng);

    // Normalize azimuth
    z(1) = std::atan2(std::sin(z(1)), std::cos(z(1)));

    return z;

    return z;
  };

  // ----------------------------------------
  // Initialize EKF
  // ----------------------------------------

  // Initial radar measurement
  const Vec3 initial_measurement = generateMeasurement(true_state);

  kf.initialize(R, initial_measurement, true_state(5), true_state(3),
                true_state(4));

  // Open CSV output
  std::ofstream csv("tracking_results.csv");

  if (!csv.is_open()) {
    std::cerr << "Cannot open CSV file\n";
    return 1;
  }

  csv << std::fixed << std::setprecision(6);
  csv << "time,true_x,true_y,"
      << "meas_x,meas_y,"
      << "est_x,est_y,"
      << "true_vx,true_vy,"
      << "est_vx,est_vy,"
      << "sigma_x,sigma_y,accepted,"
      << "meas_range,meas_azimuth,meas_vr,"
      << "innovation_r,innovation_az,"
      << "innovation_vr,nis,"
      << "true_speed,est_speed,"
      << "true_heading,est_heading,"
      << "true_yaw_rate,est_yaw_rate,"
      << "true_acceleration,est_acceleration,"
      << "sigma_speed,sigma_heading,"
      << "sigma_yaw_rate,sigma_acceleration\n";

  /*
  Time	Acceleration	Yaw rate	Motion
0–5 s	0 m/s²	0 rad/s	Straight, constant speed
5–8 s	2 m/s²	0.2 rad/s	Accelerating turn
8–20 s	0 m/s²	0 rad/s	Straight at new heading
10 s	—	—	Inject false radar measurement
  */

  for (int frame = 1; frame <= 200; ++frame) {
    const double time = frame * dt;

    // Accelerating turn between 5 and 8 s
    if (time > 5.0 && time <= 8.0) {
      true_state(5) = 2.0; // acceleration
      true_state(4) = 0.2; // yaw rate
    } else {
      true_state(5) = 0.0;
      true_state(4) = 0.0;
    }

    // ------------------------------------
    // Ground truth propagation
    // ------------------------------------

    true_state = kf.stateTransition(true_state, dt);
    // Generate radar measurement
    Vec3 measurement = generateMeasurement(true_state);

    // Introduce false range measurement
    if (frame == 100) {
      measurement(0) += 15.0;
    }

    // EKF prediction
    kf.predict(dt);

    // EKF correction
    const bool accepted = kf.update(measurement, R);

    // Convert measured position to Cartesian
    // for visualization only
    const double meas_x = measurement(0) * std::cos(measurement(1));

    const double meas_y = measurement(0) * std::sin(measurement(1));
    // ------------------------------------
    // Ground truth Cartesian velocity
    // ------------------------------------

    const double true_vx = true_state(2) * std::cos(true_state(3));

    const double true_vy = true_state(2) * std::sin(true_state(3));
    // ------------------------------------
    // Estimated Cartesian velocity
    // ------------------------------------

    const double est_vx = kf.x(2) * std::cos(kf.x(3));

    const double est_vy = kf.x(2) * std::sin(kf.x(3));

    // ------------------------------------
    // Save results
    // ------------------------------------

    csv << time << "," << true_state(0) << "," << true_state(1) << "," << meas_x
        << "," << meas_y << "," << kf.x(0) << "," << kf.x(1) << "," << true_vx
        << "," << true_vy << "," << est_vx << "," << est_vy << ","
        << std::sqrt(kf.P(0, 0)) << "," << std::sqrt(kf.P(1, 1)) << ","
        << accepted << "," << measurement(0) << "," << measurement(1) << ","
        << measurement(2) << "," << kf.last_innovation(0) << ","
        << kf.last_innovation(1) << "," << kf.last_innovation(2) << ","
        << kf.last_nis
        << ","

        // CTRA state diagnostics
        << true_state(2) << "," << kf.x(2) << "," << true_state(3) << ","
        << kf.x(3) << "," << true_state(4) << "," << kf.x(4) << ","
        << true_state(5) << "," << kf.x(5)
        << ","

        // State uncertainty
        << std::sqrt(kf.P(2, 2)) << "," << std::sqrt(kf.P(3, 3)) << ","
        << std::sqrt(kf.P(4, 4)) << "," << std::sqrt(kf.P(5, 5)) << "\n";
  }

  csv.close();

  if (!csv) {
    std::cerr << "CSV write failed\n";
    return 1;
  }

  std::cout << "Results saved to tracking_results.csv\n";

  return 0;
}
