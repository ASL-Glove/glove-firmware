# ASL Glove firmware

Arduino Nano 33 BLE Sense Rev2. Reads 5 flex sensors, 5 contact pads and the IMU,
recognizes the fingerspelled letter with a small int8 model (TensorFlow Lite Micro),
and sends each committed letter to the phone app over Bluetooth LE.

## Files

| File | What it is |
|---|---|
| `glove_firmware.ino` | Setup, BLE, data-collection mode, and the old stub classifier |
| `glove_inference.cpp/.h` | On-glove pipeline: 50 Hz sampling, calibration, commit button, sending letters |
| `glove_model.cpp/.h` | TensorFlow Lite Micro wrapper |
| `glove_features.h` | Feature math; must match `asl-ml/preprocess.py` |
| `model_data.h`, `preprocess_config.h` | **Generated** by `asl-ml/export.py`. Don't edit by hand |

Without `model_data.h` the firmware falls back to the stub classifier.

## Build and upload

Needs `arduino-cli` with core `arduino:mbed_nano` and the libraries `ArduinoBLE`,
`Arduino_BMI270_BMM150` and `Chirale_TensorFLowLite`:

```bash
arduino-cli lib install ArduinoBLE Arduino_BMI270_BMM150 Chirale_TensorFLowLite
```

Arduino requires the folder name to match the sketch name (`glove_firmware`). If your
clone is named `glove-firmware`, build from a copy:

```bash
D=$(mktemp -d)/glove_firmware && mkdir -p "$D" && cp glove_firmware.ino *.h *.cpp "$D"/
arduino-cli compile --upload -b arduino:mbed_nano:nano33ble -p /dev/cu.usbmodem101 "$D"
```

(Port: `ls /dev/cu.usbmodem*` on a Mac. If the upload fails, double-tap reset and retry.)

## Using the glove

1. **Power on and calibrate.** The RGB LED shows **blue** (get ready), then **green**
   (hold your hand OPEN, 3 s), then **red** (make a FIST, 3 s). Two green blinks = OK;
   three red blinks = a finger barely moved, so the old calibration is kept.
2. **Spell.** Form a letter, then **commit** it:
   - press the button wired between **D7 and GND**, or
   - send `b` over USB serial (Serial Monitor at 115200).

   Double letter = commit twice. J and Z: commit right after the movement.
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
