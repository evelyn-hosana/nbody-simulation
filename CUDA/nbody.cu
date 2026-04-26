#include <iostream>
#include <cmath>
#include <vector>
#include <fstream>
#include <cstdlib>
#include <tuple>
#include <ctime>
#include <cuda_runtime.h>

#define G 6.67430e-8     // Gravitational constant
#define DT 0.1           // Time step
#define NUM_BODIES 3000  // Number of bodies
#define NUM_STEPS 8000   // Number of simulation steps
#define WIDTH 1000.0     // Visualization width
#define HEIGHT 1000.0    // Visualization height
#define DEPTH 1000.0     // Visualization depth
#define BLOCK_SIZE 256   // CUDA block size

struct Body {
    double x, y, z, vx, vy, vz, mass;
};

std::vector<Body> bodies(NUM_BODIES);
std::vector<std::tuple<double, double, double>> forces(NUM_BODIES);

// device pointers
Body* d_bodies;
double* d_forces_x;
double* d_forces_y;
double* d_forces_z;

__global__ void compute_forces_kernel(Body* bodies, double* forces_x, double* forces_y, double* forces_z, int num_bodies) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_bodies) {
        double fx = 0.0, fy = 0.0, fz = 0.0;

        for (int j = 0; j < num_bodies; j++) {
            if (i == j) continue;

            double dx = bodies[j].x - bodies[i].x;
            double dy = bodies[j].y - bodies[i].y;
            double dz = bodies[j].z - bodies[i].z;

            double dist2 = dx*dx + dy*dy + dz*dz + 1e-10; // small amount avoid div by 0
            double dist = sqrt(dist2);

            double F = (G * bodies[i].mass * bodies[j].mass) / dist2;

            fx += F * dx / dist;
            fy += F * dy / dist;
            fz += F * dz / dist;
        }
        forces_x[i] = fx;
        forces_y[i] = fy;
        forces_z[i] = fz;
    }
}

void compute_forces() {
    int numBlocks = (NUM_BODIES + BLOCK_SIZE - 1) / BLOCK_SIZE;
    compute_forces_kernel<<<numBlocks, BLOCK_SIZE>>>(d_bodies, d_forces_x, d_forces_y, d_forces_z, NUM_BODIES);
    cudaDeviceSynchronize();
}

__global__ void update_positions_kernel(Body* bodies, double* forces_x, double* forces_y, double* forces_z, int num_bodies) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_bodies) {
        bodies[i].vx += (forces_x[i] / bodies[i].mass) * DT;
        bodies[i].vy += (forces_y[i] / bodies[i].mass) * DT;
        bodies[i].vz += (forces_z[i] / bodies[i].mass) * DT;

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

void update_positions() {
    int numBlocks = (NUM_BODIES + BLOCK_SIZE - 1) / BLOCK_SIZE;
    update_positions_kernel<<<numBlocks, BLOCK_SIZE>>>(d_bodies, d_forces_x, d_forces_y, d_forces_z, NUM_BODIES);
    cudaDeviceSynchronize();
}

void initialize_bodies() {
    for (int i = 0; i < NUM_BODIES; i++) {
        bodies[i] = {static_cast<double>(rand() % 1000), static_cast<double>(rand() % 1000), static_cast<double>(rand() % 1000), 0.0, 0.0, 0.0, 1e10};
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

    // allocate device memory
    cudaMalloc(&d_bodies, NUM_BODIES * sizeof(Body));
    cudaMalloc(&d_forces_x, NUM_BODIES * sizeof(double));
    cudaMalloc(&d_forces_y, NUM_BODIES * sizeof(double));
    cudaMalloc(&d_forces_z, NUM_BODIES * sizeof(double));

    // copy data to device
    cudaMemcpy(d_bodies, bodies.data(), NUM_BODIES * sizeof(Body), cudaMemcpyHostToDevice);

    clock_t start = clock(); // start timing
    run_simulation();
    clock_t end = clock(); // end timing
    double elapsed_time = double(end - start) / CLOCKS_PER_SEC;

    // copy results back to host
    cudaMemcpy(bodies.data(), d_bodies, NUM_BODIES * sizeof(Body), cudaMemcpyDeviceToHost);

    // free device memory
    cudaFree(d_bodies);
    cudaFree(d_forces_x);
    cudaFree(d_forces_y);
    cudaFree(d_forces_z);

    std::cout << "Simulation complete.\n";
    std::cout << "Number of bodies: " << NUM_BODIES << "\n";
    std::cout << "Number of steps: " << NUM_STEPS << "\n";
    std::cout << "Execution time: " << elapsed_time << " seconds\n";

    return 0;
}


./nbody