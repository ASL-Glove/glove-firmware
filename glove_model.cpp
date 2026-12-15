// glove_model.cpp: TensorFlow Lite Micro wrapper (library: Chirale_TensorFLowLite).
// Compiled only when model_data.h (from asl-ml/export.py) is in this folder.
//
// How TFLite Micro works, briefly:
//   - The model is a byte array (model_data.h) describing layers and their int8 weights.
//   - An "op resolver" lists the layer types (ops) the firmware includes code for.
//     Only listing the ops this model uses keeps the firmware small.
//   - The "tensor arena" is one fixed block of RAM where the interpreter keeps the input,
//     the output and every intermediate result. No memory is allocated after setup.
#if __has_include("model_data.h")
#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "glove_model.h"
#include "model_data.h"

namespace {
// 30 KB is plenty for this ~13k-parameter CNN (the board has ~190 KB RAM free);
// modelArenaUsed() reports the real number at startup.
constexpr int kArenaSize = 30 * 1024;
alignas(16) uint8_t tensorArena[kArenaSize];

tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input = nullptr;
TfLiteTensor *output = nullptr;
}  // namespace

bool modelBegin() {
    const tflite::Model *model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Model error: schema version mismatch (re-export with a matching TF version)");
        return false;
    }

    // The ops in this model, as listed by TensorFlow for the exported .tflite
    // (Conv1D becomes EXPAND_DIMS + CONV_2D + RESHAPE, GlobalAveragePooling1D becomes MEAN).
    // QUANTIZE/DEQUANTIZE/SQUEEZE are included in case a future export adds them.
    static tflite::MicroMutableOpResolver<10> resolver;
    resolver.AddConv2D();
    resolver.AddExpandDims();
    resolver.AddReshape();
    resolver.AddMaxPool2D();
    resolver.AddMean();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddSqueeze();

    static tflite::MicroInterpreter staticInterpreter(model, resolver, tensorArena, kArenaSize);
    interpreter = &staticInterpreter;
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("Model error: AllocateTensors failed (arena too small, or an op is missing)");
        return false;
    }
    input = interpreter->input(0);
    output = interpreter->output(0);

    // Check the model matches preprocess_config.h (catches copying only one of the two files).
    if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
        input->bytes != (size_t)(WINDOW_FRAMES * NUM_FEATURES) ||
        output->bytes != (size_t)NUM_CLASSES) {
        Serial.println("Model error: model_data.h and preprocess_config.h don't match; re-export both");
        return false;
    }
    return true;
}

bool modelPredict(const int8_t *in, float probs[NUM_CLASSES]) {
    if (!interpreter) return false;
    memcpy(input->data.int8, in, WINDOW_FRAMES * NUM_FEATURES);
    if (interpreter->Invoke() != kTfLiteOk) return false;
    // Output is int8 too: probability = (q - zero_point) * scale.
    const float scale = output->params.scale;
    const int zp = output->params.zero_point;
    for (int i = 0; i < NUM_CLASSES; i++) probs[i] = (output->data.int8[i] - zp) * scale;
    return true;
}

unsigned long modelArenaUsed() {
    return interpreter ? interpreter->arena_used_bytes() : 0;
}

#endif  // model_data.h present
