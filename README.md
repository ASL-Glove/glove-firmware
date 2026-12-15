# ASL Glove firmware

Arduino Nano 33 BLE Sense Rev2. Reads 5 flex sensors, 5 contact pads and the IMU,
recognizes the fingerspelled letter with a small int8 model (TensorFlow Lite Micro),
and sends each committed letter to the phone app over Bluetooth LE.

## Files

| File | What it is |
|---|---|
| `glove_firmware.ino` | Setup, BLE, main loop (`inferenceEngine()` → send letter), data-collection mode |
| `glove_inference.cpp/.h` | `inferenceEngine()`: 50 Hz sampling, calibration, commit button; returns the committed letter |
| `glove_model.cpp/.h` | TensorFlow Lite Micro wrapper |
| `glove_features.h` | Feature math; must match `asl-ml/preprocess.py` |
| `model_data.h`, `preprocess_config.h` | **Generated** by `asl-ml/export.py`. Don't edit by hand |

Without `model_data.h` the firmware still builds but never sends a letter.

## Build and upload

Needs `arduino-cli` with core `arduino:mbed_nano` and the libraries `ArduinoBLE`,
`Arduino_BMI270_BMM150` and `Chirale_TensorFLowLite`:

```bash
arduino-cli lib install ArduinoBLE Arduino_BMI270_BMM150 Chirale_TensorFLowLite
```

Arduino requires the folder name to match the sketch name, so clone into `glove_firmware`:

```bash
git clone https://github.com/ASL-Glove/glove-firmware.git glove_firmware
cd glove_firmware
make build
make upload PORT=/dev/cu.usbmodem101     # Linux default in the Makefile is /dev/ttyACM0
```

(Port: `ls /dev/cu.usbmodem*` on a Mac. If the upload fails, double-tap reset and retry.)

## Using the glove

1. **Power on and calibrate.** The RGB LED shows **blue** (get ready), then **green**
   (hold your hand OPEN, 3 s), **blue** again (close your hand, 3 s), then **red** (hold
   the FIST, 3 s). Blinking green = done; blinking red = a finger barely moved, so the
   old calibration is kept.
2. **Spell.** Hold a letter for about a second: once the model is confident, the letter
   is sent to the app automatically (`AUTO_COMMIT 1`, the default). Relax your hand
   between two identical letters, or commit manually:
   - press the button wired between **D7 and GND**, or
   - send `b` over USB serial (Serial Monitor at 115200).

   With a button, double letter = commit twice, and J/Z: commit right after the movement.
   Committing manually is much more accurate; set `AUTO_COMMIT 0` once a button is wired.
3. **Recalibrate** any time: hold the button 2 s, or send `c`.

The serial output shows each sent letter with its confidence and the runner-up,
a live "now:" guess 5 times a second, and the sample rate every 5 s (should be ~50 Hz).

Settings are at the top of `glove_inference.cpp` (button pin, startup calibration,
optional automatic mode, pads to ignore).

## Changing the model

In `asl-ml`: `train.py` → `export.py --artifacts <model folder> --calib <a calib.json>`,
then copy `<model folder>/firmware/model_data.h` and `preprocess_config.h` here and rebuild.

## Data collection

Set `#define DATA_COLLECTION_MODE 1` in `glove_firmware.ino` to stream raw CSV for
`asl-ml/collect.py`. Set it back to 0 before committing.
