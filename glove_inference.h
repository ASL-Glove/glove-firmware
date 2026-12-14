// glove_inference.h: the on-glove letter pipeline (sensors -> model -> commit -> BLE).
#pragma once

// True when a model was exported into this folder (model_data.h exists).
// Without one, glove_firmware.ino keeps using the old stub classifier.
bool inferenceAvailable();

// Call once from setup(), after BLE is started. Loads the model and calibrates.
void inferenceSetup();

// Call every loop(). Returns quickly; samples sensors at SAMPLE_RATE_HZ on its own clock.
void inferenceLoop();
