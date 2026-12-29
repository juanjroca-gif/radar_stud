
#include <Eigen/Dense>
#include <iostream>
#include <iomanip>
#include <random>
#include <cmath>

using Vec2 = Eigen::Vector2d;
using Vec4 = Eigen::Vector4d;
using Mat2 = Eigen::Matrix2d;
using Mat4 = Eigen::Matrix4d;
using Mat24 = Eigen::Matrix<double, 2, 4>;
using Mat42 = Eigen::Matrix<double, 4, 2>;

class RadarKalmanFilter
{
public:
    Vec4 x = Vec4::Zero();
    Mat4 P = Mat4::Identity();

    double sigma_acceleration = 2.0;

    void initialize(const Vec2& position)
    {
        x << position.x(), position.y(),
             0.0, 0.0;

        P.setZero();

        P.diagonal() << 1.0, 1.0,
                        100.0, 100.0;
    }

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

        x = (F * x).eval();
        //uncertaintity prediction
        P = (F * P * F.transpose()
             + Q).eval();
    }

    bool update(const Vec2& z,
                const Mat2& R,
                double gate = 5.991)
    {
        Mat24 H;

        H << 1.0, 0.0, 0.0, 0.0,
             0.0, 1.0, 0.0, 0.0;

        // Innovation
        const Vec2 innovation = z - H * x;

        // Innovation covariance
        const Mat2 S =
            H * P * H.transpose() + R;

        // Solve linear systems rather than
        // explicitly computing S.inverse().
        //Cholesky decomposition of S
        const Eigen::LLT<Mat2> solver(S);

        if (solver.info() != Eigen::Success)
            return false;

        // Squared Mahalanobis distance
        //d2=v^T S^-1 v
        const double d2 =
            innovation.dot(
                solver.solve(innovation));

        if (!std::isfinite(d2) || d2 > gate)
            return false;

        // Kalman gain
        const Mat42 PHt = P * H.transpose();
        /*
        const Mat42 K = P * H.transpose() * S.inverse();
        equal to K=PHt*inv(S)
        original equation: K=PH^TS^-1
        Define: A=PH^T 
        Therefore:K=AS^-1
        However, Eigen's solver.solve(B) performs the equivalent of left multiplication by the inverse: S^-1B
        We need right multiplication: AS^{-1}
        To solve this problem, transpose the Kalman gain equation: K^T=(AS^-1)^T
        We obtain: K^T=(S^-1)^TA^T
        Since the innovation covariance \(S\) is symmetric:      (S^-1)^T=S^-1
        Therefore: K^T=S^-1A^T        
        K^T=solve}(S,A^T)
        */

        const Mat42 K =
            solver.solve(PHt.transpose())
                  .transpose();

        // State correction
        x += K * innovation;

        // Joseph-form covariance update
        const Mat4 A =
            Mat4::Identity() - K * H;
        //update covariance matrix
        P = (A * P * A.transpose()
             + K * R * K.transpose()).eval();

        // Enforce numerical symmetry along diagonal
        //Psym = .5*(P + P^T)
        //eva forces to complete the epression in a temporary result before asignment
        P = (0.5 * (P + P.transpose())).eval();

        return true;
    }
};

int main()
{
    RadarKalmanFilter kf;

    constexpr double dt = 0.1;

    std::mt19937 rng(42);

    std::normal_distribution<double>
        noise(0.0, 0.5);

    Mat2 R = Mat2::Identity() * 0.25;

    Vec2 true_position(10.0, 2.0);
    Vec2 true_velocity(5.0, 0.0);

    const Vec2 initial_measurement =
        true_position +
        Vec2(noise(rng), noise(rng));

    kf.initialize(initial_measurement);

    std::cout << std::fixed
              << std::setprecision(6);

    std::cout
        << "time,true_x,true_y,"
        << "meas_x,meas_y,"
        << "est_x,est_y,"
        << "true_vx,true_vy,"
        << "est_vx,est_vy,"
        << "sigma_x,sigma_y,accepted\n";

    for (int frame = 1;
         frame <= 200;
         ++frame)
    {
        const double time = frame * dt;

        Vec2 acceleration = Vec2::Zero();

        if (time > 5.0 && time <= 8.0)
            acceleration.x() = 2.0;

        true_position +=
            true_velocity * dt +
            0.5 * acceleration * dt * dt;

        true_velocity += acceleration * dt;

        Vec2 measurement =
            true_position +
            Vec2(noise(rng), noise(rng));

        // Introduce a false measurement
        if (frame == 100)
            measurement.x() += 15.0;

        kf.predict(dt);

        const bool accepted =
            kf.update(measurement, R);

        std::cout
            << time << ","
            << true_position.x() << ","
            << true_position.y() << ","
            << measurement.x() << ","
            << measurement.y() << ","
            << kf.x(0) << ","
            << kf.x(1) << ","
            << true_velocity.x() << ","
            << true_velocity.y() << ","
            << kf.x(2) << ","
            << kf.x(3) << ","
            << std::sqrt(kf.P(0, 0)) << ","
            << std::sqrt(kf.P(1, 1)) << ","
            << accepted << "\n";
    }

    return 0;
}
