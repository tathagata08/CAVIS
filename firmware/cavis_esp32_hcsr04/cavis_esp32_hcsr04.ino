/*
 * CAVIS — ESP32 HC-SR04 Telemetry Firmware
 *
 * Hardware:
 *   - Board: ESP32 Dev Module
 *   - HC-SR04 TRIG: GPIO 5
 *   - HC-SR04 ECHO: GPIO 18 (via resistor voltage divider to 3.3V)
 *   - IR Sensor OUT: GPIO 19 (VCC: 3.3V, GND: common GND, ir_available = true)
 *
 * Outputs identical JSON frames over:
 *   1. USB Serial @ 115200 baud (newline-delimited)
 *   2. Wi-Fi SoftAP HTTP GET http://192.168.4.1/telemetry
 *
 * Uses only built-in ESP32 Arduino core libraries (WiFi.h, WebServer.h).
 */

#include <WiFi.h>
#include <WebServer.h>

// Pin configuration
constexpr int TRIG_PIN = 5;
constexpr int ECHO_PIN = 18;
constexpr int IR_PIN = 19;

// Most LM393 IR obstacle modules (e.g. FC-51 / HW-201) are active-LOW (LOW = obstacle detected).
// Verify on Serial Monitor after upload: if clear air reports ir_detected:true and blocking the
// sensor reports ir_detected:false, change IR_ACTIVE_LEVEL to HIGH and re-upload.
constexpr int IR_ACTIVE_LEVEL = LOW;

// Timing & sensor bounds
constexpr unsigned long SAMPLE_INTERVAL_MS = 250;
constexpr unsigned long ECHO_TIMEOUT_US = 30000;  // ~515 cm max wait
constexpr float MIN_DISTANCE_CM = 2.0f;
constexpr float MAX_DISTANCE_CM = 400.0f;

// Wi-Fi Access Point configuration (default AP IP: 192.168.4.1)
const char* AP_SSID = "CAVIS-ESP32";
const char* AP_PASS = "cavis1234";  // Minimum 8 chars for WPA2

WebServer server(80);

unsigned long lastSampleMs = 0;
char latestPayload[192] = "{\"distance_cm\":null,\"ir_detected\":false,\"ir_available\":true,\"timestamp\":0}";
bool latestEchoValid = false;

/**
 * Trigger HC-SR04 and compute distance in centimeters.
 * Returns true if a valid echo within [MIN_DISTANCE_CM, MAX_DISTANCE_CM] was measured.
 */
bool readUltrasonicCm(float& outDistanceCm) {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  unsigned long durationUs = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
  if (durationUs == 0) {
    return false;
  }

  float distanceCm = (static_cast<float>(durationUs) * 0.0343f) / 2.0f;
  if (distanceCm < MIN_DISTANCE_CM || distanceCm > MAX_DISTANCE_CM) {
    return false;
  }

  outDistanceCm = distanceCm;
  return true;
}

void buildTelemetryJson(
    char* buf,
    size_t bufSize,
    bool valid,
    float distanceCm,
    bool irDetected,
    unsigned long tsMs) {
  const char* irStr = irDetected ? "true" : "false";
  if (valid) {
    snprintf(
        buf,
        bufSize,
        "{\"distance_cm\":%.2f,\"ir_detected\":%s,\"ir_available\":true,\"timestamp\":%lu}",
        distanceCm,
        irStr,
        tsMs);
  } else {
    snprintf(
        buf,
        bufSize,
        "{\"distance_cm\":null,\"ir_detected\":%s,\"ir_available\":true,\"timestamp\":%lu}",
        irStr,
        tsMs);
  }
}

void handleTelemetry() {
  server.sendHeader("Cache-Control", "no-store");
  server.send(latestEchoValid ? 200 : 503, "application/json", latestPayload);
}

void handleRoot() {
  server.send(
      200,
      "text/plain",
      "CAVIS ESP32 HC-SR04 Telemetry Node. Query GET /telemetry for JSON frames.");
}

void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(IR_PIN, INPUT);
  digitalWrite(TRIG_PIN, LOW);

  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);

  server.on("/", HTTP_GET, handleRoot);
  server.on("/telemetry", HTTP_GET, handleTelemetry);
  server.begin();
}

void loop() {
  server.handleClient();

  unsigned long nowMs = millis();
  if (nowMs - lastSampleMs >= SAMPLE_INTERVAL_MS) {
    lastSampleMs = nowMs;

    float distCm = 0.0f;
    latestEchoValid = readUltrasonicCm(distCm);
    bool irDetected = (digitalRead(IR_PIN) == IR_ACTIVE_LEVEL);
    buildTelemetryJson(latestPayload, sizeof(latestPayload), latestEchoValid, distCm, irDetected, nowMs);

    // Emit identical JSON line over USB Serial for COM port mode
    Serial.println(latestPayload);
  }
}














