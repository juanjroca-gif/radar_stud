
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

// DBSCAN clustering of radar detections
// Supports different distance metrics:
// - Euclidean distance (position only)
// - Position and Doppler distance
// - Covariance-aware distance (position and Doppler with covariance)
// Includes synthetic data generation for testing
// Includes timing of clustering execution
// Outputs cluster information and noise count

struct RadarPoint
{
    double x;
    double y;
    double vr;

    double cov_xx;
    double cov_xy;
    double cov_yy;
};

enum class Metric
{
    Euclidean,//Euclidean distance
    PositionVelocity,//Position and Doppler distance.
    CovarianceAware//Covariance-aware distance.
};

struct Config
{
    Metric metric = Metric::PositionVelocity;

    double eps = 0.6;
    int min_pts = 3;

    double position_scale = 0.8;
    double velocity_scale = 1.0;

    double extent_sigma = 0.5;
};

constexpr int UNVISITED = -2;
constexpr int NOISE = -1;

double distanceSquared(
    const RadarPoint& a,
    const RadarPoint& b,
    const Config& cfg)
{
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    const double dv = a.vr - b.vr;

    if (cfg.metric == Metric::Euclidean)
    {
        return dx * dx + dy * dy;
    }

    const double velocity_term =
        dv * dv /
        (cfg.velocity_scale *
         cfg.velocity_scale);

    if (cfg.metric == Metric::PositionVelocity)
    {
        const double s2 =
            cfg.position_scale *
            cfg.position_scale;

        return (dx * dx + dy * dy) / s2
               + velocity_term;
    }

    // Combined position covariance plus
    // scattering-center extent allowance.
    const double extent_var =
        cfg.extent_sigma *
        cfg.extent_sigma;

    const double xx =
        a.cov_xx + b.cov_xx + extent_var;

    const double xy =
        a.cov_xy + b.cov_xy;

    const double yy =
        a.cov_yy + b.cov_yy + extent_var;

    const double det = xx * yy - xy * xy;

    if (xx <= 0.0 || yy <= 0.0 ||
        det <= 1e-12)
    {
        return INFINITY;
    }

    // Closed-form 2x2 quadratic form.
    const double position_term =
        (yy * dx * dx
         - 2.0 * xy * dx * dy
         + xx * dy * dy) / det;

    return position_term + velocity_term;
}

void regionQuery(
    const std::vector<RadarPoint>& points,
    int index,
    const Config& cfg,
    std::vector<int>& neighbors)
{
    neighbors.clear();

    const double threshold =
        cfg.eps * cfg.eps;

    for (int j = 0;
         j < static_cast<int>(points.size());
         ++j)
    {
        if (distanceSquared(
                points[index],
                points[j],
                cfg) <= threshold)
        {
            neighbors.push_back(j);
        }
        
    }
}

std::vector<int> dbscan(
    const std::vector<RadarPoint>& points,
    const Config& cfg)
{
    const int n =
        static_cast<int>(points.size());

    std::vector<int> labels(n, UNVISITED);

    std::vector<int> neighbors;
    std::vector<int> expanded;
    std::vector<int> queue;

    std::vector<unsigned char> queued(n, 0);

    neighbors.reserve(n);
    expanded.reserve(n);
    queue.reserve(n);

    int cluster_id = 0;

    for (int i = 0; i < n; ++i)
    {
        if (labels[i] != UNVISITED)
            continue;

        regionQuery(points, i, cfg, neighbors);

        if (static_cast<int>(neighbors.size())
            < cfg.min_pts)
        {
            labels[i] = NOISE;
            continue;
        }

        labels[i] = cluster_id;

        queue.clear();
        std::fill(queued.begin(), queued.end(), 0);

        for (int j : neighbors)
        {
            queue.push_back(j);
            queued[j] = 1;
        }

        for (std::size_t k = 0;
             k < queue.size();
             ++k)
        {
            const int j = queue[k];

            if (labels[j] == NOISE)
                labels[j] = cluster_id;

            if (labels[j] != UNVISITED)
                continue;

            labels[j] = cluster_id;

            regionQuery(points, j, cfg, expanded);

            if (static_cast<int>(expanded.size())
                > cfg.min_pts)
            {
                for (int q : expanded)
                {
                    if (!queued[q])
                    {
                        queue.push_back(q);
                        queued[q] = 1;
                    }
                }
            }
        }

        ++cluster_id;
    }

    return labels;
}

std::vector<RadarPoint> generatePoints(
    int points_per_object)
{
    std::mt19937 rng(42);

    std::normal_distribution<double>
        position_noise(0.0, 0.35);

    std::normal_distribution<double>
        velocity_noise(0.0, 0.15);

    std::uniform_real_distribution<double>
        clutter(-10.0, 10.0);

    std::vector<RadarPoint> points;

    points.reserve(
        3 * points_per_object + 20);

    auto addObject =
        [&](double x, double y, double vr)
    {
        for (int i = 0;
             i < points_per_object;
             ++i)
        {
            points.push_back({
                x + position_noise(rng),
                y + position_noise(rng),
                vr + velocity_noise(rng),
                0.04, 0.0, 0.16
            });
        }
    };

    // Nearby objects with different velocities.
    addObject(10.0, 2.0, 5.0);
    addObject(10.0, 3.2, 12.0);

    // Separate object.
    addObject(18.0, -2.0, -3.0);

    for (int i = 0; i < 20; ++i)
    {
        points.push_back({
            10.0 + clutter(rng),
            clutter(rng),
            clutter(rng),
            0.04, 0.0, 0.16
        });
    }

    return points;
}

struct Cluster
{
    double x = 0.0;
    double y = 0.0;
    double vr = 0.0;
    int count = 0;
};

void printClusters(
    const std::vector<RadarPoint>& points,
    const std::vector<int>& labels)
{
    if (labels.empty())
        return;

    const int count =
        *std::max_element(
            labels.begin(), labels.end()) + 1;

    std::vector<Cluster> clusters(count);

    int noise_count = 0;

    for (std::size_t i = 0;
         i < points.size();
         ++i)
    {
        if (labels[i] < 0)
        {
            ++noise_count;
            continue;
        }

        auto& c = clusters[labels[i]];

        c.x += points[i].x;
        c.y += points[i].y;
        c.vr += points[i].vr;
        ++c.count;
    }

    std::cout << "Clusters: " << count << '\n';
    std::cout << "Noise: " << noise_count << '\n';

    for (int i = 0; i < count; ++i)
    {
        const auto& c = clusters[i];

        std::cout
            << "Cluster " << i
            << ": points=" << c.count
            << ", x=" << c.x / c.count
            << ", y=" << c.y / c.count
            << ", vr=" << c.vr / c.count
            << '\n';
    }
}

int main()
{
    //const auto points = generatePoints(100);

    const std::vector<RadarPoint> points = {
    // Object A
    {10.0, 2.0, 5.0, 0.04, 0.0, 0.16},
    {10.1, 2.1, 5.1, 0.04, 0.0, 0.16},
    {10.2, 2.0, 4.9, 0.04, 0.0, 0.16},

    // Object B
    {10.0, 3.2, 12.0, 0.04, 0.0, 0.16},
    {10.1, 3.3, 12.1, 0.04, 0.0, 0.16},
    {10.2, 3.2, 11.9, 0.04, 0.0, 0.16},

    // Noise
    {20.0, 8.0, -4.0, 0.04, 0.0, 0.16}
};
    Config cfg;    

    for (Metric metric : {
            Metric::Euclidean,
            Metric::PositionVelocity,
            Metric::CovarianceAware})
    {
        cfg.metric = metric;

        cfg.eps =
            metric == Metric::CovarianceAware
            ? 1.0 : 0.2;

        std::cout
            << "\nMetric: "
            << static_cast<int>(metric)
            << '\n';

        const auto start =
            std::chrono::steady_clock::now();

        const auto labels = dbscan(points, cfg);

        const auto end =
            std::chrono::steady_clock::now();

        printClusters(points, labels);

        const double us =
            std::chrono::duration<double,
                std::micro>(end - start).count();

        std::cout
            << "Execution time: "
            << us << " us\n";
    }
}
