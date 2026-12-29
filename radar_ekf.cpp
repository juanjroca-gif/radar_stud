
// Eigen is commonly installed in /usr/include/eigen3, but CMake/ROS may
// add that directory to the include path. Support both layouts.
#if __has_include(<Eigen/Dense>)
#include <Eigen/Dense>
#elif __has_include(<eigen3/Eigen/Dense>)
#include <eigen3/Eigen/Dense>
#else
#error "Eigen/Dense not found. Install Eigen3 or add its include directory to the compiler include path."
#endif
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <fstream>
#include <stdexcept>

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec4 = Eigen::Vector4d;

using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;

using Mat42 = Eigen::Matrix<double, 4, 2>;
using Mat34 = Eigen::Matrix<double, 3, 4>;
using Mat43 = Eigen::Matrix<double, 4, 3>;

constexpr double PI = 3.14159265358979323846;


//Class implementing a simple Extended Kalman Filter for radar tracking
//Cartesian state: [px, py, vx, vy]
//Radar measurement: [range, azimuth, range_rate]
//Assumes constant velocity motion model and nonlinear radar measurement model
//Uses Joseph form for covariance update to ensure numerical stability
//Includes measurement gating based on Mahalanobis distance
//Includes diagnostic outputs: last innovation, last gain, last NIS
//Includes initialization from first radar measurement
//Includes prediction step with process noise based on acceleration standard deviation
//Includes update step with radar measurement and measurement noise covariance
//Includes handling of invalid inputs and numerical issues
//Includes simulation of a target with acceleration and false measurements
//Outputs tracking results to CSV file for visualization and analysis
//Uses Eigen library for linear algebra and random number generation for noise simulation

class RadarKalmanFilter
{
public:

    // Cartesian state:
    // [px, py, vx, vy]
    Vec4 x = Vec4::Zero();

    // State covariance
    Mat4 P = Mat4::Identity();

    double sigma_acceleration = 2.0;

    // Diagnostic values
    double last_nis = 0.0;

    Vec3 last_innovation = Vec3::Zero();

    Mat43 last_gain = Mat43::Zero();

    // ----------------------------------------
    // Nonlinear radar measurement function
    // Cartesian state -> radar measurement
    // ----------------------------------------

    static Vec3 measurementFunction(const Vec4& state)
    {
        const double px = state(0);
        const double py = state(1);
        const double vx = state(2);
        const double vy = state(3);

        const double r = std::hypot(px, py);

        if (r < 1e-6)
        {
            throw std::domain_error(
                "Invalid radar range");
        }

        Vec3 z_pred;

        z_pred << r,
                  std::atan2(py, px),
                  (px * vx + py * vy) / r;

        return z_pred;
    }

    // ----------------------------------------
    // Radar measurement Jacobian
    // ----------------------------------------

    static Mat34 computeJacobian(const Vec4& state)
    {
        const double px = state(0);
        const double py = state(1);
        const double vx = state(2);
        const double vy = state(3);

        const double r2 = px * px + py * py;
        const double r  = std::sqrt(r2);

        if (r < 1e-6)
        {
            throw std::domain_error(
                "Invalid radar range");
        }

        const double r3 = r2 * r;

        const double a = px * vx + py * vy;

        Mat34 H;

        H << px / r,
             py / r,
             0.0,
             0.0,

             -py / r2,
              px / r2,
              0.0,
              0.0,

              vx / r - a * px / r3,
              vy / r - a * py / r3,
              px / r,
              py / r;

        return H;
    }

    // ----------------------------------------
    // Radar measurement -> initial state
    // Assumes zero tangential velocity
    // ----------------------------------------

    static Vec4 PolarToCartesian(const Vec3& z)
    {
        const double r  = z(0);
        const double az = z(1);
        const double vr = z(2);

        const double c = std::cos(az);
        const double s = std::sin(az);

        Vec4 state;

        state << r * c,
                 r * s,
                 vr * c,
                 vr * s;

        return state;
    }

    // ----------------------------------------
    // Initialize from radar measurement
    // ----------------------------------------

    void initialize(const Vec3& z)
    {
        x = PolarToCartesian(z);

        P.setZero();

        // Simplified initial covariance.
        // High uncertainty in velocity.
        P.diagonal() << 1.0,
                        1.0,
                        100.0,
                        100.0;
    }

    // ----------------------------------------
    // Constant-velocity prediction
    // ----------------------------------------

    void predict(double dt)
    {
        Mat4 F = Mat4::Identity();

        F(0, 2) = dt;
        F(1, 3) = dt;

        Mat42 G;

        G << 0.5 * dt * dt, 0.0,
             0.0, 0.5 * dt * dt,
             dt, 0.0,
             0.0, dt;

        const Mat4 Q =
            sigma_acceleration *
            sigma_acceleration *
            G * G.transpose();

        // State prediction
        x = (F * x).eval();

        // Covariance prediction
        P = (F * P * F.transpose() + Q).eval();

        // Numerical symmetry
        P = (0.5 * (P + P.transpose())).eval();
    }

    // ----------------------------------------
    // EKF radar measurement update
    // ----------------------------------------

    bool update(
        const Vec3& z,
        const Mat3& R,
        double gate = 7.815)
    {
        last_nis = 0.0;
        last_innovation.setZero();
        last_gain.setZero();

        // 1. Validate input
        if (!x.allFinite() ||
            !P.allFinite() ||
            !z.allFinite() ||
            !R.allFinite() ||
            z(0) <= 0.0 ||
            std::hypot(x(0), x(1)) < 1e-6)
        {
            return false;
        }

        // 2. Nonlinear measurement prediction
        const Vec3 z_pred =
            measurementFunction(x);

        // 3. Measurement Jacobian
        const Mat34 H =
            computeJacobian(x);

        // 4. Innovation
        Vec3 innovation = z - z_pred;

        // Normalize azimuth residual
        innovation(1) = std::atan2(
            std::sin(innovation(1)),
            std::cos(innovation(1)));

        last_innovation = innovation;

        // 5. Innovation covariance
        const Mat3 S =
            H * P * H.transpose() + R;

        // 6. Cholesky decomposition
        const Eigen::LLT<Mat3> solver(S);

        if (solver.info() != Eigen::Success)
        {
            return false;
        }

        // 7. Squared Mahalanobis distance
        const double d2 =
            innovation.dot(
                solver.solve(innovation));

        last_nis = d2;

        // Measurement gating
        if (!std::isfinite(d2) || d2 > gate)
        {
            return false;
        }

        // 8. Kalman gain
        const Mat43 PHt =
            P * H.transpose();

        const Mat43 K =
            solver.solve(PHt.transpose())
                  .transpose();

        last_gain = K;

        // 9. State correction
        x += K * innovation;

        // 10. Joseph covariance update
        const Mat4 A =
            Mat4::Identity() - K * H;

        P = (A * P * A.transpose()
             + K * R * K.transpose()).eval();

        // 11. Numerical symmetry
        P = (0.5 * (P + P.transpose())).eval();

        return true;
    }
};

// --------------------------------------------
// Main simulation
// --------------------------------------------

int main()
{
    RadarKalmanFilter kf;

    constexpr double dt = 0.1;

    // Radar measurement standard deviations
    constexpr double sigma_r = 0.5;

    constexpr double sigma_az =
        1.0 * PI / 180.0;

    constexpr double sigma_vr = 0.2;

    std::mt19937 rng(42);

    std::normal_distribution<double>
        noise_r(0.0, sigma_r);

    std::normal_distribution<double>
        noise_az(0.0, sigma_az);

    std::normal_distribution<double>
        noise_vr(0.0, sigma_vr);

    // Radar measurement covariance
    Mat3 R = Mat3::Zero();

    R.diagonal() <<
        sigma_r * sigma_r,
        sigma_az * sigma_az,
        sigma_vr * sigma_vr;

    // Ground truth
    Vec2 true_position(10.0, 2.0);
    Vec2 true_velocity(5.0, 0.0);

    // Generate noisy radar measurement
    auto generateMeasurement =
        [&](const Vec2& position,
            const Vec2& velocity) -> Vec3
    {
        Vec4 true_state;

        true_state << position.x(),
                      position.y(),
                      velocity.x(),
                      velocity.y();

        Vec3 z =
            RadarKalmanFilter::
                measurementFunction(true_state);

        z(0) += noise_r(rng);
        z(1) += noise_az(rng);
        z(2) += noise_vr(rng);

        z(1) = std::atan2(
            std::sin(z(1)),
            std::cos(z(1)));

        return z;
    };

    // Initial radar measurement
    const Vec3 initial_measurement =
        generateMeasurement(
            true_position,
            true_velocity);

    kf.initialize(initial_measurement);

    // Open CSV output
    std::ofstream csv("tracking_results.csv");

    if (!csv.is_open())
    {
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
        << "innovation_vr,nis\n";

    for (int frame = 1; frame <= 200; ++frame)
    {
        const double time = frame * dt;

        Vec2 acceleration = Vec2::Zero();

        // Simulate target acceleration
        if (time > 5.0 && time <= 8.0)
        {
            acceleration.x() = 2.0;
        }

        // Ground-truth motion
        true_position +=
            true_velocity * dt
            + 0.5 * acceleration * dt * dt;

        true_velocity += acceleration * dt;

        // Generate radar measurement
        Vec3 measurement =
            generateMeasurement(
                true_position,
                true_velocity);

        // Introduce false range measurement
        if (frame == 100)
        {
            measurement(0) += 15.0;
        }

        // EKF prediction
        kf.predict(dt);

        // EKF correction
        const bool accepted =
            kf.update(measurement, R);

        // Convert measured position to Cartesian
        // for visualization only
        const double meas_x =
            measurement(0) *
            std::cos(measurement(1));

        const double meas_y =
            measurement(0) *
            std::sin(measurement(1));

        // Save tracking results
        csv << time << ","
            << true_position.x() << ","
            << true_position.y() << ","
            << meas_x << ","
            << meas_y << ","
            << kf.x(0) << ","
            << kf.x(1) << ","
            << true_velocity.x() << ","
            << true_velocity.y() << ","
            << kf.x(2) << ","
            << kf.x(3) << ","
            << std::sqrt(kf.P(0, 0)) << ","
            << std::sqrt(kf.P(1, 1)) << ","
            << accepted << ","
            << measurement(0) << ","
            << measurement(1) << ","
            << measurement(2) << ","
            << kf.last_innovation(0) << ","
            << kf.last_innovation(1) << ","
            << kf.last_innovation(2) << ","
            << kf.last_nis << "\n";
    }

    csv.close();

    if (!csv)
    {
        std::cerr << "CSV write failed\n";
        return 1;
    }

    std::cout
        << "Results saved to tracking_results.csv\n";

    return 0;
}
