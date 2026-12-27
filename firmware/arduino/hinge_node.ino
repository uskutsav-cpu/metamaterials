/*
 * Arduino / ESP32 sketch for one decentralized flexural-hinge unit cell.
 *
 * Wiring:
 *   - Concentric magnetic encoder (e.g. AS5600 over I2C) or quadrature optical encoder
 *   - H-bridge motor driver (e.g. DRV8833 / TB6612FNG) on PWM + DIR pins
 *   - Hardware UART links exclusively to neighbors (i - 1) and (i + 1)
 *     (optional SPI/secondary UART for i +/- 2 in pp/aa mode)
 *   - Passive TX-only USB serial logger to PC (CSV observation only; never reads gradients)
 *
 * NOTE: Pin assignments and board-specific UART ports are template defaults for
 * ESP32-S3 / Teensy 4.x; adjust after hardware selection.
 */

#include <Arduino.h>
#include <Wire.h>
#include "unit_cell.hpp"

using namespace metamaterials;

// Per-unit compile-time configuration (populated from Phase 4 calibration)
static constexpr uint8_t UNIT_ID = 0;
static constexpr uint8_t CHAIN_LENGTH = 6;
static constexpr float CALIBRATED_K_E = 1.0f;
static constexpr float CALIBRATED_TAU_MAX = 1.2f;
static constexpr float CALIBRATED_DEADBAND = 0.02f;
static constexpr float CALIBRATED_ENC_OFFSET = 0.0f;

static constexpr int PIN_PWM = 5;
static constexpr int PIN_DIR = 6;
static constexpr int PIN_BTN_FREE = 7;     // Latch free-phase angle
static constexpr int PIN_BTN_CLAMP = 8;    // Latch clamped-phase angle & update

static UnitCellController* g_ctrl = nullptr;
static NeighborPacket g_pkt_left{};
static NeighborPacket g_pkt_right{};
static NeighborPacket g_right_free{};
static NeighborPacket g_right_clamped{};

// Placeholder AS5600 12-bit angle read (0x36, reg 0x0E)
static float read_encoder_rad() {
    Wire.beginTransmission(0x36);
    Wire.write(0x0E);
    if (Wire.endTransmission(false) != 0) return 0.0f;
    Wire.requestFrom(0x36, 2);
    if (Wire.available() < 2) return 0.0f;
    uint16_t raw = (uint16_t(Wire.read()) << 8) | Wire.read();
    float rad = (static_cast<float>(raw & 0x0FFF) / 4096.0f) * 6.2831853f;
    if (rad > 3.14159265f) rad -= 6.2831853f;
    return g_ctrl->zero_encoder(rad);
}

static void drive_hbridge(float duty) {
    bool fwd = duty >= 0.0f;
    uint8_t pwm = static_cast<uint8_t>(std::min(255.0f, std::fabs(duty) * 255.0f));
    digitalWrite(PIN_DIR, fwd ? HIGH : LOW);
    analogWrite(PIN_PWM, pwm);
}

static void send_packet(HardwareSerial& port, const NeighborPacket& pkt) {
    const uint8_t header[2] = {0xAA, 0x55};
    port.write(header, 2);
    port.write(reinterpret_cast<const uint8_t*>(&pkt), sizeof(NeighborPacket));
}

static bool recv_packet(HardwareSerial& port, NeighborPacket& out_pkt) {
    while (port.available() >= static_cast<int>(2 + sizeof(NeighborPacket))) {
        if (port.read() == 0xAA && port.read() == 0x55) {
            port.readBytes(reinterpret_cast<uint8_t*>(&out_pkt), sizeof(NeighborPacket));
            return true;
        }
    }
    return false;
}

static void emit_passive_telemetry(float last_tau) {
    TelemetryFrame tf = g_ctrl->make_telemetry(last_tau);
    // Passive CSV log only: PC NEVER sends commands or gradients back.
    Serial.print(tf.unit_id); Serial.print(',');
    Serial.print(tf.theta_free, 6); Serial.print(',');
    Serial.print(tf.theta_clamped, 6); Serial.print(',');
    Serial.print(tf.k_o, 6); Serial.print(',');
    Serial.print(tf.k_p, 6); Serial.print(',');
    Serial.print(tf.k_a, 6); Serial.print(',');
    Serial.println(tf.tau_motor, 6);
}

void setup() {
    Serial.begin(115200);   // Passive logger output
    Serial1.begin(230400);  // Link to unit i - 1
    Serial2.begin(230400);  // Link to unit i + 1
    Wire.begin();

    pinMode(PIN_PWM, OUTPUT);
    pinMode(PIN_DIR, OUTPUT);
    pinMode(PIN_BTN_FREE, INPUT_PULLUP);
    pinMode(PIN_BTN_CLAMP, INPUT_PULLUP);

    UnitConfig cfg;
    cfg.unit_id = UNIT_ID;
    cfg.has_left = (UNIT_ID > 0);
    cfg.has_right = (UNIT_ID + 1 < CHAIN_LENGTH);
    cfg.enable_nonreciprocal = true;
    cfg.enable_nnn = false;
    cfg.k_e = CALIBRATED_K_E;
    cfg.tau_max = CALIBRATED_TAU_MAX;
    cfg.deadband = CALIBRATED_DEADBAND;
    cfg.enc_offset = CALIBRATED_ENC_OFFSET;
    cfg.gamma = 0.05f;
    cfg.k_star = 0.2f;

    LocalWeights init;
    init.k_o = 0.1f;
    init.k_p = 0.01f;
    init.k_a = 0.0f;
    g_ctrl = new UnitCellController(cfg, init);
}

void loop() {
    const float th = read_encoder_rad();
    const NeighborPacket self_pkt = g_ctrl->make_packet(th);
    if (g_ctrl->cfg.has_left) send_packet(Serial1, self_pkt);
    if (g_ctrl->cfg.has_right) send_packet(Serial2, self_pkt);
    if (g_ctrl->cfg.has_left) recv_packet(Serial1, g_pkt_left);
    if (g_ctrl->cfg.has_right) recv_packet(Serial2, g_pkt_right);

    const float tau = g_ctrl->compute_motor_torque(th, &g_pkt_left, &g_pkt_right);
    drive_hbridge(g_ctrl->torque_to_pwm_duty(tau));

    if (digitalRead(PIN_BTN_FREE) == LOW) {
        g_ctrl->record_free_phase(th);
        g_right_free = g_pkt_right;
    }
    if (digitalRead(PIN_BTN_CLAMP) == LOW) {
        g_ctrl->record_clamped_phase(th);
        g_right_clamped = g_pkt_right;
        g_ctrl->apply_contrastive_update(g_right_free.theta, g_right_clamped.theta);
        emit_passive_telemetry(tau);
        delay(20);
    }

    delay(1); // ~1 kHz local torque control loop
}
