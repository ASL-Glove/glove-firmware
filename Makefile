# Makefile for Arduino Nano 33 BLE Sense Rev 2 (arduino-cli)

ARDUINO_CLI = arduino-cli
FQBN        = arduino:mbed_nano:nano33ble
PORT        = /dev/ttyACM0
BUILD_DIR   = build

.PHONY: all build upload flash clean

all: build upload

build:
	$(ARDUINO_CLI) compile -e --fqbn $(FQBN) --output-dir $(BUILD_DIR) .

upload:
	$(ARDUINO_CLI) compile --upload --fqbn $(FQBN) -p $(PORT) .

flash: upload

clean:
	rm -rf $(BUILD_DIR)   
