#include <ArduinoJson.h>

// --- Paramètres hardware ---
const uint8_t IN1 = 4;   // Moteur gauche
const uint8_t IN2 = 5;
const uint8_t ENA = 9;   // PWM gauche

const uint8_t IN3 = 6;   // Moteur droit
const uint8_t IN4 = 7;
const uint8_t ENB = 10;  // PWM droit

const uint8_t ENC_LEFT_A  = 2;  // encodeur gauche
const uint8_t ENC_RIGHT_A = 3;  // encodeur droit

volatile long ticksLeft = 0;
volatile long ticksRight = 0;

// --- Paramètres motion ---
const int PWM_STOP = 0;
const int PWM_FORWARD = 160;
const int PWM_TURN = 150;

void setup() {
  Serial.begin(115200);

  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT); pinMode(ENA, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT); pinMode(ENB, OUTPUT);

  pinMode(ENC_LEFT_A, INPUT_PULLUP);
  pinMode(ENC_RIGHT_A, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_LEFT_A),  handleLeftEncoder,  RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RIGHT_A), handleRightEncoder, RISING);

  stopRobot();
  Serial.println(F("{\"status\":\"ready\"}"));
}

void loop() {
  if (!Serial.available()) return;

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  StaticJsonDocument<128> doc;
  DeserializationError err = deserializeJson(doc, line);
  if (err) {
    Serial.println(F("{\"error\":\"json\"}"));
    return;
  }

  const char* action = doc["action"];
  if (!action) return;

  if (strcmp(action, "stop") == 0) {
    stopRobot();
  } else if (strcmp(action, "resume") == 0) {
    driveForward();
  } else if (strcmp(action, "avoid") == 0) {
    const char* turnDir = doc["turn"] | "left";
    unsigned long duration = doc["duration"] | 800;
    stopRobot();
    delay(100);
    if (strcmp(turnDir, "left") == 0) {
      turnLeft();
    } else {
      turnRight();
    }
    delay(duration);
    driveForward();
  }
}

// --- Fonctions motion ---
void driveForward() {
  analogWrite(ENA, PWM_FORWARD);
  analogWrite(ENB, PWM_FORWARD);
  digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW);
  digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW);
}

void stopRobot() {
  analogWrite(ENA, PWM_STOP);
  analogWrite(ENB, PWM_STOP);
  digitalWrite(IN1, LOW); digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW); digitalWrite(IN4, LOW);
}

void turnLeft() {
  analogWrite(ENA, PWM_TURN);
  analogWrite(ENB, PWM_TURN);
  digitalWrite(IN1, LOW);  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW);
}

void turnRight() {
  analogWrite(ENA, PWM_TURN);
  analogWrite(ENB, PWM_TURN);
  digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);  digitalWrite(IN4, HIGH);
}

// --- Encodeurs ---
void handleLeftEncoder()  { ticksLeft++;  }
void handleRightEncoder() { ticksRight++; }