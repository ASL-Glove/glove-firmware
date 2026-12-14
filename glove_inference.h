// glove_inference.h: the on-glove letter pipeline (sensors -> model -> committed letter).
#pragma once

// Call once from setup(), after BLE is started. Loads the model and calibrates.
void inferenceSetup();

// Call every loop(). Samples the sensors at SAMPLE_RATE_HZ on its own clock and returns
// quickly. Returns the letter the signer just committed ('A'..'Z'), or 0 if none this call.
// Without an exported model (no model_data.h) it always returns 0.
char inferenceEngine();
