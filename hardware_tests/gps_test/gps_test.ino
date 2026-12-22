#include <HardwareSerial.h>

HardwareSerial GPSSerial(2);  // UART2 = RX2/TX2

void setup() {
  Serial.begin(115200);
  GPSSerial.begin(9600, SERIAL_8N1, 16, 17);
  Serial.println("GPS test started. Waiting for signal...");
}

void loop() {
  while (GPSSerial.available()) {
    char c = GPSSerial.read();
    Serial.print(c);
  }
}