#include <iostream>
#include <cmath>
#include <vector>
#include <fstream>
#include <cstdlib>
#include <omp.h>
#include <tuple>

#define G 6.67430e-8     // Gravitational constant
#define DT 0.1           // Time step
#define NUM_BODIES 3000  // Number of bodies
#define NUM_STEPS 8000   // Number of simulation steps
#define WIDTH 1000.0     // Visualization width
#define HEIGHT 1000.0    // Visualization height
#define DEPTH 1000.0     // Visualization depth

struct Body {
    double x, y, z, vx, vy, vz, mass;
};

std::vector<Body> bodies(NUM_BODIES);
std::vector<std::tuple<double, double, double>> forces(NUM_BODIES);

void compute_forces() {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < NUM_BODIES; i++) {
        double fx = 0.0, fy = 0.0, fz = 0.0;

        for (int j = 0; j < NUM_BODIES; j++) {
            if (i == j) continue;

            double dx = bodies[j].x - bodies[i].x;
            double dy = bodies[j].y - bodies[i].y;
            double dz = bodies[j].z - bodies[i].z;

            double dist2 = dx*dx + dy*dy + dz*dz + 1e-10; // small amount avoid div by 0
            double dist = std::sqrt(dist2);

            double F = (G * bodies[i].mass * bodies[j].mass) / dist2;

            fx += F * dx / dist;
            fy += F * dy / dist;
            fz += F * dz / dist;
        }
        // each thread writes own i, no race
        forces[i] = std::make_tuple(fx, fy, fz);
    }
}

void update_positions() {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < NUM_BODIES; i++) {
        auto [fx, fy, fz] = forces[i];

        bodies[i].vx += (fx / bodies[i].mass) * DT;
        bodies[i].vy += (fy / bodies[i].mass) * DT;
        bodies[i].vz += (fz / bodies[i].mass) * DT;

        bodies[i].x += bodies[i].vx * DT;
        bodies[i].y += bodies[i].vy * DT;
        bodies[i].z += bodies[i].vz * DT;

        // boundary rules
        if (bodies[i].x < 0.0) { bodies[i].x = 0.0; bodies[i].vx *= -1.0; }
        if (bodies[i].x > WIDTH) { bodies[i].x = WIDTH; bodies[i].vx *= -1.0; }

        if (bodies[i].y < 0.0) { bodies[i].y = 0.0; bodies[i].vy *= -1.0; }
        if (bodies[i].y > HEIGHT) { bodies[i].y = HEIGHT; bodies[i].vy *= -1.0; }

        if (bodies[i].z < 0.0) { bodies[i].z = 0.0; bodies[i].vz *= -1.0; }
        if (bodies[i].z > DEPTH) { bodies[i].z = DEPTH; bodies[i].vz *= -1.0; }
    }
}

void initialize_bodies() {
    for (int i = 0; i < NUM_BODIES; i++) {
        bodies[i] = {rand() % 1000, rand() % 1000, rand() % 1000, 0.0, 0.0, 0.0, 1e10};
    }
}


// void save_to_csv(std::ofstream &file, int step) {
//    for (int i = 0; i < NUM_BODIES; i++) {
//        file << step << "," << i << "," << bodies[i].x << "," << bodies[i].y << "," << bodies[i].z << "\n";
//    }
// }

void run_simulation() {
    // std::ofstream file("nbody_output.csv");
    // file << "step,id,x,y,z\n";
    for (int step = 0; step < NUM_STEPS; step++) {
        compute_forces();
        update_positions();
        // save_to_csv(file, step);
    }
    // file.close();
}

int main(int argc, char *argv[]) {
    initialize_bodies();

    double start = omp_get_wtime(); // start timing
    run_simulation();
    double end = omp_get_wtime(); // end timing
    double elapsed_time = end - start;

    std::cout << "Simulation complete.\n";
    std::cout << "Number of bodies: " << NUM_BODIES << "\n";
    std::cout << "Number of steps: " << NUM_STEPS << "\n";
    std::cout << "Execution time: " << elapsed_time << " seconds\n";

    return 0;
}
