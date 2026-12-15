// glove_inference.cpp: the on-glove letter pipeline.
//
//   every 20 ms (50 Hz):  read sensors -> 16 features -> ring buffer of the last WINDOW_FRAMES
//   on a COMMIT:          run the model on the buffer -> best letter -> returned to
//                         glove_firmware.ino, which sends it to the phone over BLE
//
// A letter is committed (returned, and sent to the app) in any of these ways:
//   - AUTOMATICALLY (AUTO_COMMIT 1, the default): once the model is confident about the same
//     letter for AGREEMENT_WINDOWS predictions in a row (see preprocess_config.h). No
//     button needed, so signing a letter is enough for it to appear on the phone. Less
//     accurate, and it can't do double letters (the same letter twice needs a relaxed
//     hand in between).
//   - a push button between pin COMMIT_BUTTON_PIN and GND (press = commit), or
//   - the key 'b' sent over USB serial (handy for testing at the laptop).
// In testing, committing with a button was far more accurate than automatic (7% vs ~50%
// letter error on recorded words). The planned push gesture will replace the button.
// Double letters = commit twice. Each commit returns one letter, sent as one ASCII byte
// exactly like before, so the app needs no changes.
//
// Serial commands (Serial Monitor at 115200, or any terminal):
//   b = commit the current letter     c = recalibrate (open hand, then fist)
//
// Settings below; the model's own settings come from preprocess_config.h (asl-ml/export.py).
#include <Arduino.h>
#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>

#include "glove_inference.h"

#if __has_include("model_data.h")

#include "glove_features.h"
#include "glove_model.h"

// ======================= SETTINGS =======================
// Commit button: wire a push button from this pin to GND (internal pull-up, no resistor).
// D7-D12 are free. Hold it 2+ seconds to recalibrate instead of committing.
#define COMMIT_BUTTON_PIN 7
#define LONG_PRESS_MS 2000

// 1 = calibrate at power-on. LED: blue (get ready) -> green (OPEN hand) -> blue (time to
//     close your hand) -> red (FIST) -> blinking green (done; blinking red = failed).
// 0 = use the fixed CALIB_MIN/CALIB_MAX baked in by export.py --calib.
#define STARTUP_CALIBRATION 1
// How long each blue "get ready" light lasts. Nothing is recorded while it's blue.
#define CALIB_READY_MS 3000

// 1 = send letters automatically when the model is confident and stable (no button needed).
// 0 = only the button / 'b' commit letters (more accurate; use once a button is wired).
#define AUTO_COMMIT 1

// Pads to treat as never touching (true = ignored). Must match `ignore_pads` in the
// config the model was trained with; asl-ml/export.py prints the line to use here.
// The current model was trained with every pad working, so none are ignored.
// Order: d2, d3, d4, d5, d6.
static const bool IGNORE_PAD[NUM_DIGITAL] = {false, false, false, false, false};

// Print the model's current top guess over serial this many times a second (0 = off).
#define STATUS_PRINTS_PER_S 5
// ========================================================

// Same pins as glove_firmware.ino (and the training CSV column order).
static const int ANALOG_PINS[NUM_ANALOG] = {A0, A1, A2, A3, A6};
static const int DIGITAL_PINS[NUM_DIGITAL] = {2, 3, 4, 5, 6};
static const char *FINGER_NAMES[NUM_ANALOG] = {"thumb", "index", "middle", "ring", "pinky"};

static bool modelReady = false;

// Calibration currently in use (starts as the exported defaults).
static float calibMin[NUM_ANALOG];
static float calibMax[NUM_ANALOG];

// Ring buffer of features: the newest WINDOW_FRAMES frames. ringHead = next slot to write.
static float ring[WINDOW_FRAMES][NUM_FEATURES];
static int ringHead = 0;
static int ringCount = 0;

// Last good flex reading per finger (used when a wire drops out and reads ~0).
static float lastGoodAnalog[NUM_ANALOG];
// Latest IMU values (the IMU updates at its own rate; keep the last reading).
static float imuA[3] = {0, 0, 0}, imuG[3] = {0, 0, 0};

// --------------------------------------------------------------------------
// LEDs (the Nano's RGB LED is active-LOW: writing LOW turns a color on).
static void setLed(bool r, bool g, bool b) {
    digitalWrite(LEDR, r ? LOW : HIGH);
    digitalWrite(LEDG, g ? LOW : HIGH);
    digitalWrite(LEDB, b ? LOW : HIGH);
}

// Read one raw frame in the same units as the training CSV.
static void readRawFrame(RawFrame &f) {
    for (int i = 0; i < NUM_ANALOG; i++) {
        float v = analogRead(ANALOG_PINS[i]);
        // Dropout guard: a near-zero reading is a lost wire contact, not a bend.
        if (v < DROPOUT_RAW) v = lastGoodAnalog[i];
        else lastGoodAnalog[i] = v;
        f.analog[i] = v;
    }
    for (int i = 0; i < NUM_DIGITAL; i++) {
        bool touching = digitalRead(DIGITAL_PINS[i]) == LOW;  // active-LOW pads
        f.digital[i] = (touching && !IGNORE_PAD[i]) ? 1 : 0;
    }
    if (IMU.accelerationAvailable()) IMU.readAcceleration(imuA[0], imuA[1], imuA[2]);
    if (IMU.gyroscopeAvailable()) IMU.readGyroscope(imuG[0], imuG[1], imuG[2]);
    for (int i = 0; i < 3; i++) {
        f.accel[i] = imuA[i];
        f.gyro[i] = imuG[i];
    }
}

// Copy the ring buffer (oldest frame first) into the model's int8 input.
static void buildInput(int8_t *dst) {
    int start = (ringHead - ringCount + WINDOW_FRAMES) % WINDOW_FRAMES;  // oldest frame
    for (int t = 0; t < WINDOW_FRAMES; t++) {
        const float *frame = ring[(start + t) % WINDOW_FRAMES];
        for (int k = 0; k < NUM_FEATURES; k++) *dst++ = quantizeInput(frame[k]);
    }
}

// Run the model on the current window. Returns false if the window isn't full yet.
static bool predictNow(float probs[NUM_CLASSES]) {
    if (!modelReady || ringCount < WINDOW_FRAMES) return false;
    static int8_t input[WINDOW_FRAMES * NUM_FEATURES];
    buildInput(input);
    return modelPredict(input, probs);
}

// Best class index; skipNone = only consider letters (a commit means a letter was meant).
static int bestClass(const float probs[NUM_CLASSES], bool skipNone, int exclude = -1) {
    int best = -1;
    for (int i = skipNone ? 1 : 0; i < NUM_CLASSES; i++) {
        if (i == exclude) continue;
        if (best < 0 || probs[i] > probs[best]) best = i;
    }
    return best;
}

// --------------------------------------------------------------------------
// Blink one LED color `times` times (used to show how calibration ended).
static void blinkLed(bool r, bool g, bool b, int times) {
    for (int i = 0; i < times; i++) {
        setLed(r, g, b);
        delay(200);
        setLed(false, false, false);
        delay(200);
    }
}

// Calibration: 3 s open hand + 3 s fist, then per-finger 2nd/98th percentiles,
// the same as asl-ml/collect.py + preprocess.calib_from_frames().
static void calibrate() {
    const int PHASE_FRAMES = 3 * SAMPLE_RATE_HZ;  // 3 s at 50 Hz
    static float vals[NUM_ANALOG][2 * PHASE_FRAMES];
    int n = 0;

    Serial.println("\n== Calibration: watch the LED ==");

    for (int phase = 0; phase < 2; phase++) {
        // Blue first, so the hand is already in position when recording starts. Without
        // this pause, frames from the hand still moving would end up in the calibration.
        Serial.println(phase == 0 ? "  BLUE = get ready (OPEN hand next)"
                                  : "  BLUE = close your hand now (FIST next)");
        setLed(false, false, true);
        for (unsigned long t0 = millis(); millis() - t0 < CALIB_READY_MS;) BLE.poll();

        if (phase == 0) {
            Serial.println("  GREEN = hold your hand OPEN and flat (3 s)");
            setLed(false, true, false);
        } else {
            Serial.println("  RED = make a FIST (3 s)");
            setLed(true, false, false);
        }
        for (int i = 0; i < PHASE_FRAMES; i++) {
            for (int a = 0; a < NUM_ANALOG; a++) vals[a][n] = analogRead(ANALOG_PINS[a]);
            n++;
            BLE.poll();
            delay(1000 / SAMPLE_RATE_HZ);
        }
    }
    setLed(false, false, false);

    bool ok = true;
    float newMin[NUM_ANALOG], newMax[NUM_ANALOG];
    for (int a = 0; a < NUM_ANALOG; a++) {
        if (!calibFromReadings(vals[a], n, &newMin[a], &newMax[a]) || newMax[a] - newMin[a] < 100) {
            ok = false;  // dead/unplugged sensor, or the hand didn't move
        }
    }
    if (!ok) {
        Serial.println("  Calibration looks wrong (a finger barely moved or read ~0).");
        Serial.println("  Keeping the previous calibration. Send 'c' or hold the button 2 s to retry.");
        blinkLed(true, false, false, 5);  // red blinks = failed
    } else {
        for (int a = 0; a < NUM_ANALOG; a++) { calibMin[a] = newMin[a]; calibMax[a] = newMax[a]; }
        blinkLed(false, true, false, 5);  // green blinks = done
    }
    Serial.println("  finger    min    max   span");
    for (int a = 0; a < NUM_ANALOG; a++) {
        Serial.print("  "); Serial.print(FINGER_NAMES[a]);
        Serial.print("\t"); Serial.print(calibMin[a], 0);
        Serial.print("\t"); Serial.print(calibMax[a], 0);
        Serial.print("\t"); Serial.println(calibMax[a] - calibMin[a], 0);
        lastGoodAnalog[a] = calibMin[a];
    }
    ringCount = 0;  // old frames used the old calibration; start the window fresh
    ringHead = 0;
    Serial.println("Ready. Form a letter, then press the button (or send 'b').\n");
}

// --------------------------------------------------------------------------
// Pick the highest-probability LETTER from probs (a commit means a letter was meant, so
// 'none' is skipped), and print it with the runner-up so mistakes are easy to diagnose.
static char pickLetter(const float probs[NUM_CLASSES]) {
    int best = bestClass(probs, true);
    int second = bestClass(probs, true, best);
    char letter = CLASS_LABELS[best];
    Serial.print(">> COMMIT "); Serial.print(letter);
    Serial.print("  ("); Serial.print(probs[best] * 100, 0); Serial.print("%");
    Serial.print(", next: "); Serial.print(CLASS_LABELS[second]);
    Serial.print(" "); Serial.print(probs[second] * 100, 0); Serial.print("%)");
    if (probs[best] < CONFIDENCE_THRESHOLD) Serial.print("  low confidence");
    Serial.println();
    return letter;
}

// Commit from serial 'b': read the window ending now. Returns 0 if not possible yet.
static char commitLetter() {
    float probs[NUM_CLASSES];
    if (predictNow(probs)) return pickLetter(probs);
    Serial.println("(commit ignored: still filling the first window)");
    return 0;
}

// Optional automatic mode: return a letter once the model agrees AGREEMENT_WINDOWS times in a
// row above the threshold (same rule as asl-ml/evaluate_words.py decode()); otherwise 0.
static char autoCommitStep(const float probs[NUM_CLASSES]) {
    static int candidate = 0, streak = 0, stable = 0;
    int best = bestClass(probs, false);
    int label = probs[best] >= CONFIDENCE_THRESHOLD ? best : 0;  // 0 = none
    streak = (label == candidate) ? streak + 1 : 1;
    candidate = label;
    if (streak >= AGREEMENT_WINDOWS && label != stable) {
        stable = label;
        if (stable != 0) {
            Serial.print(">> AUTO-COMMIT "); Serial.println(CLASS_LABELS[stable]);
            return CLASS_LABELS[stable];
        }
    }
    return 0;
}

// --------------------------------------------------------------------------
void inferenceSetup() {
    analogReadResolution(ADC_BITS);  // 12-bit, like the training data
    pinMode(LEDR, OUTPUT); pinMode(LEDG, OUTPUT); pinMode(LEDB, OUTPUT);
    setLed(false, false, false);
#if COMMIT_BUTTON_PIN >= 0
    pinMode(COMMIT_BUTTON_PIN, INPUT_PULLUP);
#endif
    for (int a = 0; a < NUM_ANALOG; a++) {
        calibMin[a] = CALIB_MIN[a];
        calibMax[a] = CALIB_MAX[a];
        lastGoodAnalog[a] = CALIB_MIN[a];
    }

    modelReady = modelBegin();
    if (modelReady) {
        Serial.print("Letter model loaded: window "); Serial.print(WINDOW_FRAMES);
        Serial.print(" frames at "); Serial.print(SAMPLE_RATE_HZ);
        Serial.print(" Hz, arena used "); Serial.print(modelArenaUsed()); Serial.println(" bytes");
        // Time one prediction. It must stay well under one sample period (20 ms at 50 Hz),
        // or sampling slows down while the model runs.
        static int8_t zeros[WINDOW_FRAMES * NUM_FEATURES] = {0};
        float probs[NUM_CLASSES];
        unsigned long t0 = micros();
        modelPredict(zeros, probs);
        Serial.print("One prediction takes "); Serial.print((micros() - t0) / 1000.0f, 1);
        Serial.println(" ms");
    } else {
        Serial.println("Letter model FAILED to load; the glove will not send letters.");
        for (int i = 0; i < 5; i++) { setLed(true, false, false); delay(300); setLed(false, false, false); delay(300); }
    }
#if STARTUP_CALIBRATION
    calibrate();
#else
    Serial.println("Using the fixed calibration from export.py (send 'c' to recalibrate).");
#endif
}

char inferenceEngine() {
    BLE.poll();
    char letter = 0;  // the committed letter to return this call, if any

    // ---- serial commands ----
    bool commitRequested = false;
    while (Serial.available()) {
        int ch = Serial.read();
        if (ch == 'b' || ch == 'B') commitRequested = true;
        else if (ch == 'c' || ch == 'C') calibrate();
    }

    // ---- commit button (debounced). Commit on a short press, recalibrate on a long hold.
    // The letter is read at the moment of the PRESS (the hand is still in the sign), and
    // sent when the button is released, unless it was held for LONG_PRESS_MS.
#if COMMIT_BUTTON_PIN >= 0
    static bool lastRaw = HIGH, stableState = HIGH;
    static unsigned long lastChangeMs = 0, pressMs = 0;
    static bool havePressReading = false, longHandled = false;
    static float pressProbs[NUM_CLASSES];
    bool raw = digitalRead(COMMIT_BUTTON_PIN);
    if (raw != lastRaw) { lastChangeMs = millis(); lastRaw = raw; }
    if (millis() - lastChangeMs > 25 && raw != stableState) {  // 25 ms debounce
        stableState = raw;
        if (stableState == LOW) {                 // pressed
            pressMs = millis();
            longHandled = false;
            havePressReading = predictNow(pressProbs);
        } else if (!longHandled) {                // released after a short press
            if (havePressReading) letter = pickLetter(pressProbs);
        }
    }
    if (stableState == LOW && !longHandled && millis() - pressMs >= LONG_PRESS_MS) {
        longHandled = true;   // held long: recalibrate, don't send a letter
        calibrate();
    }
#endif

    if (commitRequested) letter = commitLetter();

    // ---- fixed-rate sampling (same scheduling as data-collection mode) ----
    static const unsigned long PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
    static unsigned long nextSampleUs = micros();
    if ((long)(micros() - nextSampleUs) < 0) return letter;  // not time yet
    nextSampleUs += PERIOD_US;
    if ((long)(micros() - nextSampleUs) > (long)PERIOD_US) nextSampleUs = micros() + PERIOD_US;

    RawFrame f;
    readRawFrame(f);
    frameToFeatures(f, calibMin, calibMax, ring[ringHead]);
    ringHead = (ringHead + 1) % WINDOW_FRAMES;
    if (ringCount < WINDOW_FRAMES) ringCount++;

    // ---- periodic prediction: live status over serial, and optional auto mode ----
    static unsigned int frameNo = 0;
    frameNo++;
    if (frameNo % INFERENCE_EVERY == 0) {
        float probs[NUM_CLASSES];
        if (predictNow(probs)) {
#if AUTO_COMMIT
            char autoLetter = autoCommitStep(probs);
            if (autoLetter) letter = autoLetter;
#endif
#if STATUS_PRINTS_PER_S > 0
            static unsigned long lastStatusMs = 0;
            if (Serial && millis() - lastStatusMs >= 1000UL / STATUS_PRINTS_PER_S) {
                lastStatusMs = millis();
                int best = bestClass(probs, false);
                Serial.print("now: "); Serial.print(CLASS_LABELS[best]);
                Serial.print(" "); Serial.print(probs[best] * 100, 0); Serial.println("%");
            }
#endif
        }
    }

    // ---- actual sample rate every 5 s (should be ~50 Hz) ----
    static unsigned long rateStartMs = millis();
    static unsigned int rateCount = 0;
    rateCount++;
    if (millis() - rateStartMs >= 5000) {
        if (Serial) {
            Serial.print("# sample rate: ");
            Serial.print(rateCount * 1000.0f / (millis() - rateStartMs), 1);
            Serial.println(" Hz");
        }
        rateStartMs = millis();
        rateCount = 0;
    }
    return letter;
}

#else  // no model_data.h in this folder

void inferenceSetup() {
    Serial.println("No letter model: copy model_data.h + preprocess_config.h from asl-ml/export.py.");
}
char inferenceEngine() { return 0; }

#endif
