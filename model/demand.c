/* Regional terms of the map's Larson update and demand-weighted response time. */
#include "calibration.h"

unsigned tract_count(void) {
    return TRACTS;
}

void dispatch_values(unsigned service, unsigned units, const unsigned *order,
                     const double *busy, const double *q, double lambda, double mu,
                     double *values, double *rank_load) {
    double prefix[TRACTS];
    for (unsigned tract = 0; tract < TRACTS; ++tract) {
        prefix[tract] = 1.0;
    }
    for (unsigned unit = 0; unit < units; ++unit) {
        values[unit] = 1.0;
    }
    for (unsigned rank = 0; rank < units; ++rank) {
        for (unsigned unit = 0; unit < units; ++unit) {
            rank_load[unit] = 0.0;
        }
        for (unsigned tract = 0; tract < TRACTS; ++tract) {
            unsigned unit = order[tract * units + rank];
            rank_load[unit] += lambda * demand[service][tract] * q[rank] * prefix[tract];
            prefix[tract] *= busy[unit];
        }
        for (unsigned unit = 0; unit < units; ++unit) {
            values[unit] += rank_load[unit] / mu;
        }
    }
}

double mean_response(unsigned service, const double *times) {
    double total_time = 0.0;
    double total_weight = 0.0;
    for (unsigned tract = 0; tract < TRACTS; ++tract) {
        total_time += demand[service][tract] * times[tract];
        total_weight += demand[service][tract];
    }
    return total_time / total_weight;
}
