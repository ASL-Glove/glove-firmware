// glove_features.h: turn one raw sensor frame into the 16 model features.
//
// This MUST do exactly what asl-ml/preprocess.py frames_to_features() does, or the
// model sees different numbers on the glove than it saw in training:
//   flex   a0 a1 a2 a3 a6  -> clip((raw - calib_min) / (calib_max - calib_min), 0, 1)
//   pads   d2 .. d6        -> 1 if touching, else 0
//   accel  ax ay az (g)    -> clip(g / ACCEL_RANGE_G, -1, 1)
//   gyro   gx gy gz (dps)  -> clip(dps / GYRO_RANGE_DPS, -1, 1)
//
// Plain C++ with no Arduino calls, so it can also be compiled on a laptop and
// checked against the Python version (asl-ml/check_features.py does this).
#pragma once
#include <math.h>
#include <stdint.h>

#include "preprocess_config.h"

// One raw reading, in the same units as the training CSV.
struct RawFrame {
    float analog[NUM_ANALOG];     // ADC counts, 12-bit (0..4095)
    uint8_t digital[NUM_DIGITAL]; // 1 = pad touching
    float accel[3];               // g
    float gyro[3];                // degrees per second
};

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Fill out[NUM_FEATURES] in the training column order: 5 flex, 5 pads, 3 accel, 3 gyro.
static inline void frameToFeatures(const RawFrame &f, const float calibMin[NUM_ANALOG],
                                   const float calibMax[NUM_ANALOG], float out[NUM_FEATURES]) {
    int k = 0;
    for (int i = 0; i < NUM_ANALOG; i++) {
        float span = calibMax[i] - calibMin[i];
        if (span < 1.0f) span = 1.0f;  // same guard as Python: np.maximum(hi - lo, 1.0)
        out[k++] = clampf((f.analog[i] - calibMin[i]) / span, 0.0f, 1.0f);
    }
    for (int i = 0; i < NUM_DIGITAL; i++) out[k++] = f.digital[i] ? 1.0f : 0.0f;
    for (int i = 0; i < 3; i++) out[k++] = clampf(f.accel[i] / ACCEL_RANGE_G, -1.0f, 1.0f);
    for (int i = 0; i < 3; i++) out[k++] = clampf(f.gyro[i] / GYRO_RANGE_DPS, -1.0f, 1.0f);
}

// Float feature -> int8 model input. The int8 model expects q = round(x / scale + zero_point),
// clipped to -128..127 (the same formula export.py uses for its int8-vs-float check).
static inline int8_t quantizeInput(float x) {
    float q = roundf(x / INPUT_SCALE + INPUT_ZERO_POINT);
    return (int8_t)clampf(q, -128.0f, 127.0f);
}

// Calibration from open-hand + fist readings of ONE flex channel, like Python's
// calib_from_frames(): 2nd and 98th percentiles, so one noisy sample can't stretch the
// range. vals is sorted in place. Readings below DROPOUT_RAW are skipped: a near-zero
// reading means a wire lost contact (seen on the index sensor), not a real bend.
#define DROPOUT_RAW 500.0f
static inline bool calibFromReadings(float *vals, int n, float *outMin, float *outMax) {
    // Drop dropout readings by compacting the array.
    int m = 0;
    for (int i = 0; i < n; i++) if (vals[i] >= DROPOUT_RAW) vals[m++] = vals[i];
    if (m < 10) return false;  // too few good readings to trust
    // Insertion sort: at most a few hundred values, runs once at startup.
    for (int i = 1; i < m; i++) {
        float v = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > v) { vals[j + 1] = vals[j]; j--; }
        vals[j + 1] = v;
    }
    // Linear-interpolated percentile, the same method numpy uses by default.
    auto pct = [&](float p) {
        float pos = p / 100.0f * (m - 1);
        int lo = (int)pos;
        int hi = lo + 1 < m ? lo + 1 : lo;
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo);
    };
    float lo = pct(2.0f), hi = pct(98.0f);
    float span = hi - lo;
    if (span < 1.0f) span = 1.0f;
    *outMin = lo;
    *outMax = lo + span;
    return true;
}
