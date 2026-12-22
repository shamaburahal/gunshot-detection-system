#include <driver/i2s.h>


#define I2S_WS   25   // LRCL
#define I2S_SD   33   // DOUT
#define I2S_SCK  26   // BCLK

#define I2S_PORT I2S_NUM_0
#define SAMPLE_RATE 16000
#define BUFFER_LEN  512

int32_t samples[BUFFER_LEN];

void setup() {
  Serial.begin(115200);
  delay(500);

  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = (i2s_comm_format_t)(I2S_COMM_FORMAT_STAND_I2S),
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = BUFFER_LEN,
    .use_apll = false
  };

  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);

  Serial.println("I2S microphone test started.");
  Serial.println("Watch the numbers below - clap or talk near the mic.");
}

void loop() {
  size_t bytes_read;
  i2s_read(I2S_PORT, samples, sizeof(samples), &bytes_read, portMAX_DELAY);

  int samples_read = bytes_read / sizeof(int32_t);

  int32_t peak = 0;
  for (int i = 0; i < samples_read; i++) {
    int32_t val = abs(samples[i] >> 14);
    if (val > peak) peak = val;
  }

  Serial.print("Volume: ");
  Serial.print(peak);
  Serial.print("  ");
  int bars = map(peak, 0, 5000, 0, 50);
  bars = constrain(bars, 0, 50);
  for (int i = 0; i < bars; i++) Serial.print("|");
  Serial.println();
}