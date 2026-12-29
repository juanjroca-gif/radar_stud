
#include <cmath>
#include <iostream>
#include <iomanip>

constexpr double PI = 3.14159265358979323846;

struct Vec2 {
    double x;
    double y;
};

struct Covariance2D {
    double xx;
    double xy;
    double yy;
};

struct RadarDetection {
    double range;
    double azimuth;
    double radial_velocity;

    double sigma_range;
    double sigma_azimuth;
    double sigma_velocity;
};

struct RadarMount {
    double x;
    double y;
    double yaw;
};

struct EgoMotion {
    double vx;
    double vy;
    double yaw_rate;
};

struct VelVehFrame {
    double vx;
    double vy;
    double azimuth;
};

double degToRad(double deg)
{
    return deg * PI / 180.0;
}

Vec2 toVehiclePosition(
    const RadarDetection& detection,
    const RadarMount& mount)
{
    const double theta =
        detection.azimuth + mount.yaw;

    return {
        mount.x + detection.range * std::cos(theta),
        mount.y + detection.range * std::sin(theta)
    };
}


Vec2 toSensorFrame(
    const RadarDetection& detection,
    const RadarMount& mount)
{
    const double theta =
        detection.azimuth + mount.yaw;

    return {
        mount.x + detection.range * std::cos(theta),
        mount.y + detection.range * std::sin(theta)
    };
}

Covariance2D computeCovariance(
    const RadarDetection& detection,
    const RadarMount& mount)
{
    const double theta =
        detection.azimuth + mount.yaw;

    const double c = std::cos(theta);
    const double s = std::sin(theta);

    const double var_r =
        detection.sigma_range *
        detection.sigma_range;

    const double sigma_t =
        detection.range *
        detection.sigma_azimuth;

    const double var_t = sigma_t * sigma_t;

    return {
        c * c * var_r + s * s * var_t,
        c * s * (var_r - var_t),
        s * s * var_r + c * c * var_t
    };
}

Vec2 sensorVelocity(
    const EgoMotion& ego,
    const RadarMount& mount)
{
    return {
        ego.vx - ego.yaw_rate * mount.y,
        ego.vy + ego.yaw_rate * mount.x
    };
}

double expectedStaticDoppler(
    const RadarDetection& detection,
    const RadarMount& mount,
    const EgoMotion& ego)
{
    const Vec2 velocity =
        sensorVelocity(ego, mount);

    const double theta =
        detection.azimuth + mount.yaw;

    return -(
        velocity.x * std::cos(theta) +
        velocity.y * std::sin(theta)
    );
}

double compensatedDoppler(
    const RadarDetection& detection,
    const RadarMount& mount,
    const EgoMotion& ego)
{
    return detection.radial_velocity -
           expectedStaticDoppler(
               detection, mount, ego);
}

bool isStaticCandidate(
    const RadarDetection& detection,
    const RadarMount& mount,
    const EgoMotion& ego)
{
    const double residual =
        compensatedDoppler(
            detection, mount, ego);

    const Vec2 v = sensorVelocity(ego, mount);

    const double theta =
        detection.azimuth + mount.yaw;

    // Sensitivity of predicted Doppler
    // to angular measurement error.
    const double derivative =
        v.x * std::sin(theta) -
        v.y * std::cos(theta);

    const double angular_error =
        derivative * detection.sigma_azimuth;

    // Illustrative projected ego-motion
    // uncertainty, in m/s.
    constexpr double sigma_ego = 0.2;

    const double variance =
        detection.sigma_velocity *
        detection.sigma_velocity +
        angular_error * angular_error +
        sigma_ego * sigma_ego;

    const double sigma = std::sqrt(variance);

    return std::abs(residual) <= 3.0 * sigma;
}

int main()
{
    const RadarDetection detection{
        50.0,
        degToRad(0.0),
        -8.7,
        0.1,
        degToRad(1.0),
        0.1
    };

    const RadarMount mount{
        0.0, 0.0, 0.0
    };

    const EgoMotion ego{
        10.0, 0.0, 0.5
    };

    const Vec2 position =
        toVehiclePosition(detection, mount);

    const Covariance2D covariance =
        computeCovariance(detection, mount);

    const double expected =
        expectedStaticDoppler(
            detection, mount, ego);

    const double residual =
        compensatedDoppler(
            detection, mount, ego);

    std::cout << std::fixed
              << std::setprecision(4);

    std::cout << "Position: "
              << position.x << ", "
              << position.y << '\n';

    std::cout << "Covariance:\n"
              << covariance.xx << " "
              << covariance.xy << '\n'
              << covariance.xy << " "
              << covariance.yy << '\n';


    std::cout << "sigma:\n"
              << std::sqrt(covariance.xx) << " "              
              << std::sqrt(covariance.yy) << '\n';

    std::cout << "Expected static Doppler: "
              << expected << '\n';

    std::cout << "Compensated Doppler: "
              << residual << '\n';

    std::cout << "Static candidate: "
              << std::boolalpha
              << isStaticCandidate(
                     detection, mount, ego)
              << '\n';
}
