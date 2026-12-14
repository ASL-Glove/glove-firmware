#include <Arduino_BMI270_BMM150.h>
#include <ArduinoBLE.h>

// On-glove letter model (glove_inference.cpp). Active when model_data.h from
// asl-ml/export.py is in this folder; otherwise the stub classifier below is used.
#include "glove_inference.h"

#define ANALOG_INPUT_NUM 5
#define DIGITAL_INPUT_NUM 5

// ---- Data collection mode (for ML training) ----
// 0 = normal glove behaviour: the letter model + BLE (see glove_inference.cpp),
//     or the stub classifier at 5 Hz if no model has been exported into this folder
// 1 = stream raw sensor CSV over Serial at a fixed 50 Hz for asl-ml/collect.py
//     Columns: t_ms,a0,a1,a2,a3,a6,d2,d3,d4,d5,d6,ax,ay,az,gx,gy,gz
//     (must match asl-ml/config.yaml; lines starting with '#' are ignored by collect.py)
#define DATA_COLLECTION_MODE 0
#define COLLECT_RATE_HZ 50

// BLE Service & Characteristic (predicted letter as a single ASCII byte)
BLEService aslService("ef58b65f-1036-475c-bac9-22f0fd9f4040");
BLEByteCharacteristic letterChar("3acbe7e6-3476-4563-8b69-8751d8c8552f", BLERead | BLENotify);

// Hardware Pin Definitions (Nano 33 BLE Sense Rev2)
// Reserved: A4 & A5 for I2C bus
const int ANALOG_PINS[5]  = {A0, A1, A2, A3, A6};
const int DIGITAL_PINS[5] = {2, 3, 4, 5, 6};

// Structure to hold normalized sensor readings
struct SensorFrame {
    float analogNormalized[5];
    bool digitalState[5];
    float gyroNormalized[3]; // X, Y, Z angular velocity [-1.0, 1.0]
};

void setup() {
    Serial.begin(115200);

    // Wait for Serial monitor connection (optional, useful for debugging)
    while (!Serial && millis() < 4000);

    // Pin Configuration
    for (int i = 0; i < 5; i++) {
        pinMode(ANALOG_PINS[i], INPUT);
    }
    for (int i = 0; i < 5; i++) {
        pinMode(DIGITAL_PINS[i], INPUT_PULLUP);
    }

    // Initialize Rev2 IMU
    if (!IMU.begin()) {
        Serial.println("Error: Failed to initialize BMI270 IMU!");
        while (1);
    }

    // --- BLE Init ---
    if (!BLE.begin()) {
        Serial.println("Error: Failed to initialize BLE!");
        while (1);
    }
    BLE.setLocalName("ASL Glove");
    BLE.setAdvertisedService(aslService);
    aslService.addCharacteristic(letterChar);
    BLE.addService(aslService);
    letterChar.writeValue(0);  // initial value
    BLE.advertise();

    Serial.println("ASL Glove Initialized. Waiting for BLE connection...");

#if DATA_COLLECTION_MODE
    analogReadResolution(12);  // raw 0..4095 for training data
    Serial.println("# DATA_COLLECTION_MODE: t_ms,a0,a1,a2,a3,a6,d2,d3,d4,d5,d6,ax,ay,az,gx,gy,gz");
#else
    if (inferenceAvailable()) inferenceSetup();  // load the model, calibrate
#endif
}

void loop() {
#if DATA_COLLECTION_MODE
    dataCollectionLoop();
    return;
#endif

    // Real letter model: sample at 50 Hz, send a letter over BLE on each commit.
    if (inferenceAvailable()) {
        inferenceLoop();
        return;
    }

    SensorFrame frame{};
    readSensors(frame);

    // Send over BLE if a central is connected and the letter changed
    // One write per letter event: a new sign, or the same sign repeated after neutral.
    static char lastPredicted = 0;          // 0 = neutral
    char predictedLetter = stubInferenceEngine(frame);

    BLEDevice central = BLE.central();
    if (central && central.connected()) {
        if (predictedLetter != lastPredicted) {
            lastPredicted = predictedLetter;
            if (predictedLetter != 0) {
                letterChar.writeValue((uint8_t)predictedLetter);   // neutral is never transmitted
            }
        }
    }


    // Print raw normalized inputs and predicted letter to Serial Monitor
    printFrameAndPrediction(frame, predictedLetter);

    delay(200); // 5 Hz update rate
}

// Read physical inputs and normalize values
void readSensors(SensorFrame &frame) {
    for (int i = 0; i < ANALOG_INPUT_NUM; i++) {
        // 10-bit ADC read (0 - 1023) scaled to 0.0 - 1.0 range
        frame.analogNormalized[i] = analogRead(ANALOG_PINS[i]) / 1023.0f;
    }
    for (int i = 0; i < 5; i++) {
        // Active LOW contacts pulled to GND when pressed
        frame.digitalState[i] = (digitalRead(DIGITAL_PINS[i]) == LOW);
    }

    // Read Gyroscope (+/- 2000 deg/s scaled to [-1.0, 1.0])
    if (IMU.gyroscopeAvailable()) {
        float gx, gy, gz;
        IMU.readGyroscope(gx, gy, gz);
        frame.gyroNormalized[0] = gx / 2000.0f;
        frame.gyroNormalized[1] = gy / 2000.0f;
        frame.gyroNormalized[2] = gz / 2000.0f;
    }
}

// Placeholder function to simulate classification before TFLite model is added
char stubInferenceEngine(const SensorFrame &frame) {
    // Simple heuristic placeholder
    if (frame.digitalState[0] && frame.digitalState[1]) {
        return 'A';
    } else if (frame.analogNormalized[0] > 0.7f) {
        return 'B';
    } else if (frame.analogNormalized[1] > 0.7f) {
        return 'C';
    }
    return '0';
}

// Format output for Serial Monitor inspection
void printFrameAndPrediction(const SensorFrame &frame, char letter) {
    Serial.print("Analog: ");
    for (int i = 0; i < ANALOG_INPUT_NUM; i++) {
        Serial.print(frame.analogNormalized[i], 2);
        Serial.print(" ");
    }

    Serial.print("| Digital: ");
    for (int i = 0; i < 5; i++) {
        Serial.print(frame.digitalState[i]);
        Serial.print(" ");
    }

    Serial.print(" | Gyro(X,Y,Z): ");
    Serial.print(frame.gyroNormalized[0], 2);
    Serial.print(" ");
    Serial.print(frame.gyroNormalized[1], 2);
    Serial.print(" ");
    Serial.print(frame.gyroNormalized[2], 2);

    Serial.print(" --> Letter: ");
    Serial.println(letter);
}

// ---- Data collection: raw CSV at a fixed rate ----
// Uses micros() scheduling instead of delay() so samples are evenly spaced.
// Keeps the last IMU reading if a new one isn't ready yet (never sends garbage).
void dataCollectionLoop() {
    static const unsigned long PERIOD_US = 1000000UL / COLLECT_RATE_HZ;
    static unsigned long nextSampleUs = micros();
    static float ax = 0, ay = 0, az = 0, gx = 0, gy = 0, gz = 0;

    if ((long)(micros() - nextSampleUs) < 0) return;  // not time yet
    nextSampleUs += PERIOD_US;
    // If we fell far behind (e.g. Serial blocked), resync instead of bursting.
    if ((long)(micros() - nextSampleUs) > (long)PERIOD_US) nextSampleUs = micros() + PERIOD_US;

    unsigned long now = millis();
    if (IMU.accelerationAvailable()) IMU.readAcceleration(ax, ay, az);
    if (IMU.gyroscopeAvailable())    IMU.readGyroscope(gx, gy, gz);

    // Build the whole CSV line in memory, then send it with ONE Serial.write.
    // (~30 separate Serial.print calls per line limited the stream to ~33 Hz
    // over the Nano's USB serial; one write per line keeps up with 50 Hz.)
    char line[160];
    int n = 0;
    n = appendUInt(line, n, now);
    for (int i = 0; i < ANALOG_INPUT_NUM; i++) {
        line[n++] = ',';
        n = appendUInt(line, n, analogRead(ANALOG_PINS[i]));
    }
    for (int i = 0; i < DIGITAL_INPUT_NUM; i++) {
        line[n++] = ',';
        line[n++] = (digitalRead(DIGITAL_PINS[i]) == LOW) ? '1' : '0';
    }
    line[n++] = ','; n = appendFixed(line, n, ax, 3);
    line[n++] = ','; n = appendFixed(line, n, ay, 3);
    line[n++] = ','; n = appendFixed(line, n, az, 3);
    line[n++] = ','; n = appendFixed(line, n, gx, 2);
    line[n++] = ','; n = appendFixed(line, n, gy, 2);
    line[n++] = ','; n = appendFixed(line, n, gz, 2);
    line[n++] = '\n';
    Serial.write((const uint8_t *)line, n);

    // Every 5 s, report the rate actually achieved (collect.py ignores '#' lines).
    static unsigned long rateStartMs = now;
    static unsigned int rateCount = 0;
    rateCount++;
    if (now - rateStartMs >= 5000) {
        Serial.print("# actual rate: ");
        Serial.print(rateCount * 1000.0f / (now - rateStartMs), 1);
        Serial.println(" Hz");
        rateStartMs = now;
        rateCount = 0;
    }
}

// Append an unsigned integer as decimal text at buf[n]; returns the new length.
int appendUInt(char *buf, int n, unsigned long v) {
    char tmp[12];
    int k = 0;
    do { tmp[k++] = '0' + (v % 10); v /= 10; } while (v > 0);
    while (k > 0) buf[n++] = tmp[--k];
    return n;
}

// Append a float with a fixed number of decimals (e.g. -0.982) at buf[n].
// Done by hand because printf("%f") isn't reliably supported on this core.
int appendFixed(char *buf, int n, float v, int decimals) {
    unsigned long scale = 1;
    for (int i = 0; i < decimals; i++) scale *= 10;
    if (v < 0) { buf[n++] = '-'; v = -v; }
    unsigned long scaled = (unsigned long)(v * scale + 0.5f);   // round
    n = appendUInt(buf, n, scaled / scale);
    buf[n++] = '.';
    unsigned long frac = scaled % scale;
    for (unsigned long d = scale / 10; d > 0; d /= 10) {        // keep leading zeros
        buf[n++] = '0' + (frac / d) % 10;
    }
    return n;
}
