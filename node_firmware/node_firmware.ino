/**
 * node_firmware.ino
 * Gunshot detection node — ESP32 + SPH0645 I2S mic + ATGM336H GPS
 *
 * ── Wiring ──────────────────────────────────────────────────────────────────
 *  SPH0645 microphone          ATGM336H GPS module
 *    VDD  → 3.3 V               VCC  → 3.3 V
 *    GND  → GND                 GND  → GND
 *    BCLK → GPIO 26             TX   → GPIO 16  (ESP32 RX2)
 *    LRCL → GPIO 25             RX   → GPIO 17  (ESP32 TX2)
 *    DOUT → GPIO 33             PPS  → GPIO 34
 *    SEL  → GND  (left channel)
 *
 * ── Required Arduino libraries ──────────────────────────────────────────────
 *    PubSubClient 2.8, ArduinoJson 7, TinyGPSPlus 1.0.3
 *
 * ── How it works ────────────────────────────────────────────────────────────
 *  Timing
 *    - The GPS PPS pulse marks the exact start of each UTC second. The time of
 *      that second is taken only from the GGA sentence (the first one after the
 *      pulse), so a late sentence can never shift the clock by one second.
 *    - A dedicated audio task records the microphone continuously. Every
 *      sample has an index, and the sample index is mapped to the PPS-locked
 *      clock, so any sample's arrival time is known to a few microseconds.
 *  Audio
 *    - The last few seconds of audio are kept in memory (ring buffer).
 *    - On a loud impulse the node publishes a small detection message.
 *    - The server then asks ALL nodes for the same time window
 *      (gunshot/cmd/fetch) and aligns the recordings by cross-correlation,
 *      so nodes that heard the sound but did not trigger still count.
 *    - Live listening: gunshot/cmd/live streams the microphone on demand.
 *
 * ── MQTT topics ─────────────────────────────────────────────────────────────
 *    out  gunshot/status/<id>      heartbeat JSON, once per second
 *    out  gunshot/detections/<id>  detection JSON
 *    out  gunshot/clip/<id>        requested audio window (binary, see below)
 *    out  gunshot/live/<id>        live audio chunks (binary, see below)
 *    in   gunshot/cmd/fetch        {"req":N,"s":sec,"us":micros,"n":samples}
 *    in   gunshot/cmd/live         {"node":"node_0"|"all","on":true|false}
 *
 *  Binary audio messages: 24-byte little-endian header, then int16 samples.
 *    char[4] magic ("GSC1" clip / "GSL1" live), uint32 req-or-seq,
 *    double start_epoch (Unix seconds of the first sample),
 *    float sample_rate (measured), uint32 sample_count
 */

#include <WiFi.h>
#include <ESPmDNS.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <TinyGPSPlus.h>
#include <driver/i2s.h>
#include <HardwareSerial.h>
#include <esp_heap_caps.h>

// ── Identity (change for each ESP32) ─────────────────────────────────────────
#define NODE_ID "node_0"

// 0 = raw live position, follows every GPS fix
// 1 = freeze position after 30 s of stable GPS (fixed rooftop nodes)
// 2 = smoothed live position; keeps the last known position when the fix drops
#define LOCK_POSITION 2

// ── Network ───────────────────────────────────────────────────────────────────
#define WIFI_SSID     "YOUR_WIFI_NAME"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"

// The broker (Raspberry Pi) is found by its network name, so it keeps working
// when the hotspot hands out new addresses. MQTT_HOST is only a fallback.
#define MQTT_HOSTNAME "gunshot-server"
#define MQTT_HOST "192.168.1.100"
#define MQTT_PORT 1883

// ── Microphone pins (SPH0645 via I2S) ────────────────────────────────────────
#define PIN_I2S_WS   25
#define PIN_I2S_SD   33
#define PIN_I2S_SCK  26
#define I2S_PORT     I2S_NUM_0
#define SAMPLE_RATE  16000
#define AUD_BUF      256          // samples per DMA buffer (16 ms)
#define AUD_DMA_BUFS 8            // 128 ms of DMA buffering

// ── Detection sensitivity ─────────────────────────────────────────────────────
// First-stage amplitude gate. After >>14 shift, range is 0-262144.
// The ML classifier on the server is the real guard against false positives.
static const int32_t  THRESHOLD   = 40000;
static const float    SPIKE_RATIO = 3.5f;    // peak must be 3.5x background
static const uint32_t COOLDOWN_MS = 2000;
static const float    BG_ALPHA    = 0.0025f; // per 16 ms buffer (~6 s time constant)

// ── Audio memory ──────────────────────────────────────────────────────────────
static const int32_t RING_MAX_SAMPLES = 3 * SAMPLE_RATE;   // up to 3 s
static const int32_t RING_MIN_SAMPLES = SAMPLE_RATE * 3 / 2; // at least 1.5 s
static const int32_t RING_MARGIN      = SAMPLE_RATE / 2;   // never read the oldest 0.5 s
static const uint32_t MAX_CLIP_SAMPLES = SAMPLE_RATE;      // 1 s per request
static const uint32_t FETCH_TIMEOUT_MS = 3000;
static const uint32_t LIVE_CHUNK       = SAMPLE_RATE / 4;  // 0.25 s per live message
static const uint32_t LIVE_TIMEOUT_MS  = 10000;            // stop if not renewed

// Snapshot of the audio clock, shared between the audio task and loop().
// (Defined before any function so Arduino's generated prototypes can use it.)
struct AudioSnap {
  bool    ready;
  int64_t n, t, total;
  double  us;
};

// ── GPS ───────────────────────────────────────────────────────────────────────
HardwareSerial GPSSerial(2);
TinyGPSPlus    gps;
// GGA is the first sentence after each PPS pulse. RMC comes ~0.8 s later at
// 9600 baud and can arrive after the NEXT pulse, so only GGA time is paired
// with a PPS edge (RMC is still used for the date).
TinyGPSCustom  ggaTimeGN(gps, "GNGGA", 1);
TinyGPSCustom  ggaTimeGP(gps, "GPGGA", 1);

#define PIN_PPS 34

// PPS rising edge marks the exact start of each UTC second.
static volatile int64_t ppsUs = 0;   // esp_timer time of the latest PPS edge
static portMUX_TYPE ppsMux = portMUX_INITIALIZER_UNLOCKED;

static void IRAM_ATTR onPps() {
  int64_t t = esp_timer_get_time();
  portENTER_CRITICAL_ISR(&ppsMux);
  ppsUs = t;
  portEXIT_CRITICAL_ISR(&ppsMux);
}

static int64_t lastPpsUs() {
  portENTER_CRITICAL(&ppsMux);
  int64_t t = ppsUs;
  portEXIT_CRITICAL(&ppsMux);
  return t;
}

// Time base: Unix time baseEpochUs happened at esp_timer time baseTimerUs.
// Only touched from the main loop.
static bool    timeValid   = false;
static bool    ppsSynced   = false;
static int64_t baseEpochUs = 0;
static int64_t baseTimerUs = 0;

// Node's own GPS position.
static double   nodeLat   = 0.0;
static double   nodeLon   = 0.0;
static bool     posValid  = false;
static uint32_t lastFixMs = 0;     // millis() of the last accepted fix

// Mode 1: once GPS stays within ~11 m for 30 s, lock it in permanently.
static double   stableLat     = 0.0;
static double   stableLon     = 0.0;
static uint32_t stableStartMs = 0;
static bool     posLocked     = false;
static const double   POS_THRESHOLD_DEG = 0.0001; // ~11 m
static const uint32_t STABLE_TIME_MS    = 30000;  // 30 s

// Mode 2: smoothing and outlier rejection.
static const float    MAX_HDOP      = 3.0f;
static const int      MIN_SATS      = 5;
static const double   SMOOTH_ALPHA  = 0.15;
static const double   JUMP_M        = 10.0;
static const int      JUMP_CONFIRM  = 3;
static const uint32_t FIX_LOST_MS   = 3000;

// ── MQTT ─────────────────────────────────────────────────────────────────────
WiFiClient   netClient;
PubSubClient mqtt(netClient);

// ─────────────────────────────────────────────────────────────────────────────
// GPS time
// ─────────────────────────────────────────────────────────────────────────────

// Days since 1970-01-01 for a civil date.
static int64_t daysFromCivil(int y, int mon, int day) {
  if (mon < 3) { y--; mon += 12; }
  return 365LL * y + y / 4 - y / 100 + y / 400 + (153 * mon - 457) / 5 + day - 719469LL;
}

// Called when a GGA sentence arrives. Its time names the second that began at
// the latest PPS edge. Without PPS, fall back to sentence arrival time.
static const int64_t GGA_MAX_DELAY_US = 900000;  // later than this = ambiguous
static int64_t lastSyncPps   = 0;
static int     mismatchCount = 0;

static void syncTime(const char* hhmmss) {
  if (!(gps.date.isValid() && gps.date.year() >= 2024)) return;
  if (strlen(hhmmss) < 6) return;
  for (int i = 0; i < 6; i++) if (hhmmss[i] < '0' || hhmmss[i] > '9') return;
  int h   = (hhmmss[0] - '0') * 10 + (hhmmss[1] - '0');
  int m   = (hhmmss[2] - '0') * 10 + (hhmmss[3] - '0');
  int sec = (hhmmss[4] - '0') * 10 + (hhmmss[5] - '0');
  if (h > 23 || m > 59 || sec > 60) return;

  // Date from RMC. Just after midnight, GGA can already be in the next day
  // while the last RMC still carries the old date.
  int64_t days = daysFromCivil(gps.date.year(), gps.date.month(), gps.date.day());
  if (gps.time.isValid() && gps.time.hour() == 23 && h == 0) days += 1;
  int64_t ggaEpochUs = (days * 86400LL + h * 3600LL + m * 60LL + sec) * 1000000LL;

  int64_t now = esp_timer_get_time();
  int64_t pps = lastPpsUs();
  bool havePps = pps != 0 && (now - pps) >= 0 && (now - pps) < GGA_MAX_DELAY_US;

  if (havePps) {
    if (pps == lastSyncPps) return;          // already handled this edge
    lastSyncPps = pps;
    if (ppsSynced) {
      int64_t predicted = baseEpochUs + ((pps - baseTimerUs + 500000) / 1000000) * 1000000;
      if (predicted != ggaEpochUs) {
        // One odd reading (e.g. a sentence parsed late) must not move the
        // clock; only a disagreement that persists is accepted.
        if (++mismatchCount < 3) return;
        Serial.printf("[GPS] Second corrected by %+lld s\n",
                      (long long)((ggaEpochUs - predicted) / 1000000));
      }
    }
    mismatchCount = 0;
    baseEpochUs = ggaEpochUs;
    baseTimerUs = pps;
  } else {
    mismatchCount = 0;
    baseEpochUs = ggaEpochUs;
    baseTimerUs = now;
  }

  if (havePps != ppsSynced || !timeValid) {
    Serial.printf("[GPS] Time synced %s: epoch=%.6f\n",
                  havePps ? "to PPS" : "WITHOUT PPS (inaccurate)",
                  (double)baseEpochUs / 1e6);
  }
  ppsSynced = havePps;
  timeValid = true;
}

// Unix time (seconds) of the given esp_timer instant.
static double timestampAt(int64_t timerUs) {
  if (!timeValid) return 0.0;
  return (double)(baseEpochUs + (timerUs - baseTimerUs)) / 1e6;
}

static bool ppsOk() {
  int64_t pps = lastPpsUs();
  return ppsSynced && pps != 0 && (esp_timer_get_time() - pps) < 1500000;
}

// ─────────────────────────────────────────────────────────────────────────────
// GPS position
// ─────────────────────────────────────────────────────────────────────────────

static void acceptSmoothedFix(double lat, double lon) {
  if (gps.hdop.isValid() && gps.hdop.hdop() > MAX_HDOP) return;
  if (gps.satellites.isValid() && (int)gps.satellites.value() < MIN_SATS) return;
  lastFixMs = millis();

  if (!posValid) {
    nodeLat = lat; nodeLon = lon; posValid = true;
    return;
  }

  static int jumpCount = 0;
  if (TinyGPSPlus::distanceBetween(nodeLat, nodeLon, lat, lon) > JUMP_M) {
    if (++jumpCount >= JUMP_CONFIRM) {
      nodeLat = lat; nodeLon = lon; jumpCount = 0;
    }
    return;
  }
  jumpCount = 0;
  nodeLat += SMOOTH_ALPHA * (lat - nodeLat);
  nodeLon += SMOOTH_ALPHA * (lon - nodeLon);
}

static const char* gpsState() {
  if (!posValid) return "NONE";
  if (LOCK_POSITION == 1) return posLocked ? "LOCKED" : "OK";
  if (LOCK_POSITION == 2) return (millis() - lastFixMs > FIX_LOST_MS) ? "LAST" : "LIVE";
  return "OK";
}

static void pollGPS() {
  while (GPSSerial.available()) {
    if (gps.encode(GPSSerial.read())) {
      if (gps.location.isUpdated() && gps.location.isValid() && LOCK_POSITION == 2) {
        acceptSmoothedFix(gps.location.lat(), gps.location.lng());
      } else if (gps.location.isUpdated() && gps.location.isValid() && !posLocked) {
        nodeLat   = gps.location.lat();
        nodeLon   = gps.location.lng();
        posValid  = true;
        lastFixMs = millis();

        if (LOCK_POSITION == 1) {
          double dLat = fabs(nodeLat - stableLat);
          double dLon = fabs(nodeLon - stableLon);
          if (dLat > POS_THRESHOLD_DEG || dLon > POS_THRESHOLD_DEG) {
            stableLat     = nodeLat;
            stableLon     = nodeLon;
            stableStartMs = millis();
          } else if (millis() - stableStartMs >= STABLE_TIME_MS) {
            posLocked = true;
            Serial.printf("[GPS] Position LOCKED: %.6f, %.6f\n", nodeLat, nodeLon);
          }
        }
      }
      if (ggaTimeGN.isUpdated()) syncTime(ggaTimeGN.value());
      else if (ggaTimeGP.isUpdated()) syncTime(ggaTimeGP.value());
    }
  }

  static bool warned = false;
  if (!warned && millis() > 10000 && gps.charsProcessed() < 10) {
    Serial.println("[WARN] No GPS data received — check wiring (GPIO 16/17).");
    warned = true;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Audio task: continuous recording, sample clock, detection
// ─────────────────────────────────────────────────────────────────────────────

static int16_t* ring    = nullptr;
static int32_t  ringLen = 0;

static portMUX_TYPE audMux = portMUX_INITIALIZER_UNLOCKED;

// Shared with the main loop (guarded by audMux).
static int64_t audTotal  = 0;      // samples recorded so far
static bool    mapReady  = false;  // esp_timer time of sample N =
static int64_t mapN      = 0;      //   mapT + (N - mapN) * mapUs
static int64_t mapT      = 0;
static double  mapUs     = 1e6 / SAMPLE_RATE;
static bool    detPending = false;
static int64_t detSample  = 0;
static int32_t detPeak    = 0;
static float   detRatio   = 0.0f;
static int32_t peakSinceStatus = 0;

// Display only (single 32-bit values).
static volatile int32_t lastPeak = 0;
static volatile int32_t lastBg   = 0;

static AudioSnap audioSnap() {
  AudioSnap s;
  portENTER_CRITICAL(&audMux);
  s.ready = mapReady; s.n = mapN; s.t = mapT; s.us = mapUs; s.total = audTotal;
  portEXIT_CRITICAL(&audMux);
  return s;
}

static int64_t sampleToTimer(const AudioSnap& s, int64_t n) {
  return s.t + (int64_t)llround((double)(n - s.n) * s.us);
}

static int64_t timerToSample(const AudioSnap& s, int64_t t) {
  return s.n + (int64_t)llround((double)(t - s.t) / s.us);
}

static void audioTask(void*) {
  static int32_t raw[AUD_BUF];
  const int HIST = 16;
  int64_t histN[HIST], histT[HIST];
  int histHead = 0, histCount = 0;

  int64_t total = 0;
  int32_t wpos = 0;
  float bg = 0.0f;
  uint32_t lastDetMs = 0;
  bool firstDet = true;

  int64_t winStartT = 0;
  int64_t winBestD = INT64_MAX, winN = 0, winT = 0;

  for (;;) {
    size_t br = 0;
    if (i2s_read(I2S_PORT, raw, sizeof(raw), &br, portMAX_DELAY) != ESP_OK || br == 0) continue;
    int64_t tEnd = esp_timer_get_time();   // ~ when the last sample arrived
    int n = (int)(br / sizeof(int32_t));

    int32_t peak = 0;
    for (int i = 0; i < n; i++) {
      int32_t a = abs(raw[i] >> 14);
      if (a > peak) peak = a;
      ring[wpos] = (int16_t)(raw[i] >> 16);
      if (++wpos == ringLen) wpos = 0;
    }
    int onset = 0;
    for (int i = 0; i < n; i++) {
      if (abs(raw[i] >> 14) >= peak / 2) { onset = i; break; }
    }

    // Detection gate: loud + impulse-shaped + cooldown
    bg = BG_ALPHA * (float)peak + (1.0f - BG_ALPHA) * bg;
    float ratio = (bg > 20.0f) ? (float)peak / bg : 0.0f;
    bool trig = (firstDet || millis() - lastDetMs > COOLDOWN_MS) &&
                peak > THRESHOLD && ratio > SPIKE_RATIO;
    if (trig) { lastDetMs = millis(); firstDet = false; }

    // Sample clock: the lowest (time - nominal sample time) in each second is
    // the read with the least scheduling delay. Fitting those points gives
    // the exact time of every sample and the true sample rate.
    int64_t nEnd = total + n;
    int64_t d = tEnd - (nEnd * 125) / 2;     // nominal 62.5 us per sample
    if (winStartT == 0) winStartT = tEnd;
    if (d < winBestD) { winBestD = d; winN = nEnd; winT = tEnd; }
    bool newPoint = false;
    double us = 62.5;
    if (tEnd - winStartT >= 1000000) {
      histN[histHead] = winN; histT[histHead] = winT;
      histHead = (histHead + 1) % HIST;
      if (histCount < HIST) histCount++;
      winStartT = tEnd; winBestD = INT64_MAX;
      newPoint = true;
      int newest = (histHead + HIST - 1) % HIST;
      int oldest = (histHead + HIST - histCount) % HIST;
      if (histCount >= 5) {
        double cand = (double)(histT[newest] - histT[oldest]) /
                      (double)(histN[newest] - histN[oldest]);
        if (cand > 62.0 && cand < 63.0) us = cand;
      }
    }
    int newest = (histHead + HIST - 1) % HIST;

    portENTER_CRITICAL(&audMux);
    audTotal = nEnd;
    if (newPoint) {
      mapN = histN[newest]; mapT = histT[newest]; mapUs = us; mapReady = true;
    }
    if (peak > peakSinceStatus) peakSinceStatus = peak;
    if (trig) {
      detPending = true; detSample = total + onset; detPeak = peak; detRatio = ratio;
    }
    portEXIT_CRITICAL(&audMux);

    total = nEnd;
    lastPeak = peak;
    lastBg = (int32_t)bg;
  }
}

static bool setupAudio() {
  // Size the ring buffer to the memory actually available.
  size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
  size_t freeHeap = ESP.getFreeHeap();
  int32_t byBlock = (int32_t)((largest > 4096 ? largest - 4096 : 0) / sizeof(int16_t));
  int32_t byFree  = (int32_t)((freeHeap > 140000 ? freeHeap - 140000 : 0) / sizeof(int16_t));
  int32_t len = min(RING_MAX_SAMPLES, min(byBlock, byFree));
  len -= len % AUD_BUF;
  if (len < RING_MIN_SAMPLES) len = RING_MIN_SAMPLES;
  ring = (int16_t*)malloc(len * sizeof(int16_t));
  if (!ring) {
    Serial.printf("[AUDIO] ERROR: cannot allocate %d samples (free %u, block %u)\n",
                  (int)len, (unsigned)freeHeap, (unsigned)largest);
    return false;
  }
  memset(ring, 0, len * sizeof(int16_t));
  ringLen = len;
  Serial.printf("[AUDIO] Ring buffer %.2f s (free heap now %u)\n",
                (double)ringLen / SAMPLE_RATE, (unsigned)ESP.getFreeHeap());

  i2s_config_t cfg = {
    .mode                 = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate          = SAMPLE_RATE,
    .bits_per_sample      = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format       = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = (i2s_comm_format_t)(I2S_COMM_FORMAT_STAND_I2S),
    .intr_alloc_flags     = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count        = AUD_DMA_BUFS,
    .dma_buf_len          = AUD_BUF,
    .use_apll             = false
  };
  i2s_pin_config_t pins = {
    .bck_io_num   = PIN_I2S_SCK,
    .ws_io_num    = PIN_I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num  = PIN_I2S_SD
  };
  if (i2s_driver_install(I2S_PORT, &cfg, 0, NULL) != ESP_OK ||
      i2s_set_pin(I2S_PORT, &pins) != ESP_OK) {
    Serial.println("[AUDIO] ERROR: I2S setup failed");
    return false;
  }

  // Same core as loop(), higher priority: it wakes the moment each DMA buffer
  // completes, which keeps sample timing tight. WiFi runs on the other core.
  xTaskCreatePinnedToCore(audioTask, "audio", 4096, NULL, 10, NULL, 1);
  Serial.println("[AUDIO] Microphone recording continuously.");
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// WiFi + MQTT
// ─────────────────────────────────────────────────────────────────────────────

static void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.printf("[WiFi] Connecting to '%s'", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    pollGPS();
    if (millis() - start > 20000) {
      Serial.println("\n[WiFi] Timeout — retrying.");
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      start = millis();
    }
  }
  Serial.printf("\n[WiFi] Connected. IP: %s\n", WiFi.localIP().toString().c_str());
}

// Look up the Pi by name (mDNS); fall back to the fixed address.
static IPAddress brokerIp;

static void resolveBroker() {
  static bool mdnsStarted = false;
  if (!mdnsStarted) mdnsStarted = MDNS.begin(NODE_ID);
  IPAddress ip = mdnsStarted ? MDNS.queryHost(MQTT_HOSTNAME, 2000) : IPAddress();
  if (ip != IPAddress()) {
    brokerIp = ip;
    Serial.printf("[MQTT] Found %s.local at %s\n", MQTT_HOSTNAME, ip.toString().c_str());
  } else {
    brokerIp.fromString(MQTT_HOST);
    Serial.printf("[MQTT] %s.local not found, using %s\n", MQTT_HOSTNAME, MQTT_HOST);
  }
  mqtt.setServer(brokerIp, MQTT_PORT);
}

static void reconnectMQTT() {
  while (!mqtt.connected()) {
    connectWiFi();
    resolveBroker();
    Serial.printf("[MQTT] Connecting to %s:%d ...", brokerIp.toString().c_str(), MQTT_PORT);
    if (mqtt.connect(NODE_ID)) {
      Serial.println(" OK");
      mqtt.subscribe("gunshot/cmd/fetch");
      mqtt.subscribe("gunshot/cmd/live");
    } else {
      Serial.printf(" failed (state=%d). Retrying in 3 s.\n", mqtt.state());
      uint32_t t = millis();
      while (millis() - t < 3000) { pollGPS(); delay(10); }
    }
  }
}

// ── Commands from the server ─────────────────────────────────────────────────
struct Fetch {
  bool     active;
  uint32_t req;
  int64_t  epochUs;
  uint32_t n;
  uint32_t receivedMs;
};
static const int FETCH_SLOTS = 4;
static Fetch fetches[FETCH_SLOTS];

static bool     liveOn     = false;
static uint32_t liveUntil  = 0;
static int64_t  liveNext   = -1;
static uint32_t liveSeq    = 0;

static void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  JsonDocument doc;
  if (deserializeJson(doc, payload, length)) return;

  if (strcmp(topic, "gunshot/cmd/fetch") == 0) {
    uint32_t req = doc["req"] | 0u;
    uint32_t s   = doc["s"]   | 0u;
    int32_t  us  = doc["us"]  | 0;
    uint32_t n   = doc["n"]   | 0u;
    if (s == 0 || n == 0) return;
    for (int i = 0; i < FETCH_SLOTS; i++) {
      if (!fetches[i].active) {
        fetches[i].active     = true;
        fetches[i].req        = req;
        fetches[i].epochUs    = (int64_t)s * 1000000LL + us;
        fetches[i].n          = min(n, MAX_CLIP_SAMPLES);
        fetches[i].receivedMs = millis();
        return;
      }
    }
    Serial.println("[FETCH] queue full, request dropped");
  } else if (strcmp(topic, "gunshot/cmd/live") == 0) {
    const char* node = doc["node"] | "";
    if (strcmp(node, NODE_ID) != 0 && strcmp(node, "all") != 0) return;
    bool on = doc["on"] | false;
    if (on) {
      if (!liveOn) { liveNext = -1; Serial.println("[LIVE] streaming started"); }
      liveOn = true;
      liveUntil = millis() + LIVE_TIMEOUT_MS;
    } else if (liveOn) {
      liveOn = false;
      Serial.println("[LIVE] streaming stopped");
    }
  }
}

// Publish samples [startN, startN+count) from the ring as one binary message.
static bool publishAudio(const char* topic, const char* magic, uint32_t id,
                         int64_t startN, uint32_t count, const AudioSnap& s) {
  uint8_t hdr[24];
  double startEpoch = timestampAt(sampleToTimer(s, startN));
  float fs = (float)(1e6 / s.us);
  memcpy(hdr, magic, 4);
  memcpy(hdr + 4, &id, 4);
  memcpy(hdr + 8, &startEpoch, 8);
  memcpy(hdr + 16, &fs, 4);
  memcpy(hdr + 20, &count, 4);

  if (!mqtt.beginPublish(topic, 24 + count * 2, false)) return false;
  bool ok = mqtt.write(hdr, 24) == 24;

  static int16_t chunk[512];
  uint32_t done = 0;
  int32_t idx = count ? (int32_t)(startN % ringLen) : 0;
  while (ok && done < count) {
    uint32_t k = min((uint32_t)512, count - done);
    for (uint32_t j = 0; j < k; j++) {
      chunk[j] = ring[idx];
      if (++idx == ringLen) idx = 0;
    }
    ok = mqtt.write((const uint8_t*)chunk, k * 2) == k * 2;
    done += k;
  }
  return mqtt.endPublish() && ok;
}

static void serviceFetches() {
  for (int i = 0; i < FETCH_SLOTS; i++) {
    Fetch& f = fetches[i];
    if (!f.active) continue;
    AudioSnap s = audioSnap();
    bool timedOut = millis() - f.receivedMs > FETCH_TIMEOUT_MS;

    if (!s.ready || !timeValid) {
      if (timedOut) {
        publishAudio("gunshot/clip/" NODE_ID, "GSC1", f.req, 0, 0, s);
        Serial.printf("[FETCH] req %u: no time sync, sent empty\n", (unsigned)f.req);
        f.active = false;
      }
      continue;
    }

    int64_t timer  = baseTimerUs + (f.epochUs - baseEpochUs);
    int64_t startN = timerToSample(s, timer);
    int64_t oldest = s.total - ringLen + RING_MARGIN;

    if (startN < 0 || startN < oldest) {
      publishAudio("gunshot/clip/" NODE_ID, "GSC1", f.req, 0, 0, s);
      Serial.printf("[FETCH] req %u: window too old, sent empty\n", (unsigned)f.req);
      f.active = false;
    } else if (startN + f.n <= s.total) {
      bool ok = publishAudio("gunshot/clip/" NODE_ID, "GSC1", f.req, startN, f.n, s);
      Serial.printf("[FETCH] req %u: %s %u samples\n", (unsigned)f.req,
                    ok ? "sent" : "SEND FAILED", (unsigned)f.n);
      f.active = false;
    } else if (timedOut) {
      publishAudio("gunshot/clip/" NODE_ID, "GSC1", f.req, 0, 0, s);
      Serial.printf("[FETCH] req %u: window not recorded in time, sent empty\n", (unsigned)f.req);
      f.active = false;
    }
    // else: window not fully recorded yet, try again next loop
  }
}

static void serviceLive() {
  if (!liveOn) return;
  if ((int32_t)(liveUntil - millis()) <= 0) {
    liveOn = false;
    Serial.println("[LIVE] streaming stopped (timeout)");
    return;
  }
  AudioSnap s = audioSnap();
  if (liveNext < 0 || s.total - liveNext > SAMPLE_RATE) {
    liveNext = s.total - LIVE_CHUNK;   // start (or catch up) at "now"
    if (liveNext < 0) return;
  }
  if (s.total >= liveNext + (int64_t)LIVE_CHUNK) {
    publishAudio("gunshot/live/" NODE_ID, "GSL1", liveSeq++, liveNext, LIVE_CHUNK, s);
    liveNext += LIVE_CHUNK;
  }
}

// ── Outgoing JSON ─────────────────────────────────────────────────────────────
static const uint32_t STATUS_INTERVAL_MS = 1000;

static void publishStatus() {
  AudioSnap s = audioSnap();
  portENTER_CRITICAL(&audMux);
  int32_t vol = peakSinceStatus;
  peakSinceStatus = 0;
  portEXIT_CRITICAL(&audMux);

  JsonDocument doc;
  doc["node_id"] = NODE_ID;
  if (posValid) {
    doc["lat"] = serialized(String(nodeLat, 7));
    doc["lon"] = serialized(String(nodeLon, 7));
  }
  doc["gps"] = gpsState();
  doc["pps"] = ppsOk();
  if (timeValid) doc["clock"] = serialized(String(timestampAt(esp_timer_get_time()), 3));
  doc["vol"]  = vol;
  doc["thr"]  = THRESHOLD;
  doc["fs"]   = serialized(String(1e6 / s.us, 2));
  doc["audio"] = s.ready;
  doc["ring"] = serialized(String((double)ringLen / SAMPLE_RATE, 2));
  doc["heap"] = ESP.getFreeHeap();
  doc["live"] = liveOn;

  char payload[384];
  size_t len = serializeJson(doc, payload, sizeof(payload));
  mqtt.publish("gunshot/status/" NODE_ID, (const uint8_t*)payload, len, false);
}

static void publishDetection(double ts, int32_t peak, float ratio) {
  JsonDocument doc;
  doc["node_id"] = NODE_ID;
  char tsBuf[32];
  snprintf(tsBuf, sizeof(tsBuf), "%.6f", ts);
  doc["timestamp"] = serialized(tsBuf);
  doc["lat"] = serialized(String(posValid ? nodeLat : 32.1133, 7));
  doc["lon"] = serialized(String(posValid ? nodeLon : 34.8044, 7));
  doc["confidence"] = 0;
  doc["peak"] = peak;

  char payload[256];
  size_t len = serializeJson(doc, payload, sizeof(payload));
  bool ok = mqtt.publish("gunshot/detections/" NODE_ID, (const uint8_t*)payload, len, false);
  Serial.printf("\n*** IMPULSE peak=%d ratio=%.1f ts=%.6f — detection %s ***\n",
                (int)peak, ratio, ts, ok ? "published" : "PUBLISH FAILED");
}

static void serviceDetection() {
  bool pending; int64_t sample; int32_t peak; float ratio;
  portENTER_CRITICAL(&audMux);
  pending = detPending; sample = detSample; peak = detPeak; ratio = detRatio;
  detPending = false;
  portEXIT_CRITICAL(&audMux);
  if (!pending) return;

  AudioSnap s = audioSnap();
  if (!timeValid || !s.ready) {
    Serial.println("[DETECT] impulse ignored — no GPS time yet");
    return;
  }
  publishDetection(timestampAt(sampleToTimer(s, sample)), peak, ratio);
}

// ─────────────────────────────────────────────────────────────────────────────
// Arduino entry points
// ─────────────────────────────────────────────────────────────────────────────

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== Gunshot Detector Node: " NODE_ID " ===");

  GPSSerial.setRxBufferSize(2048);      // survive long MQTT sends without losing NMEA
  GPSSerial.begin(9600, SERIAL_8N1, 16, 17);
  pinMode(PIN_PPS, INPUT);
  attachInterrupt(digitalPinToInterrupt(PIN_PPS), onPps, RISING);

  // Audio first: the ring buffer needs one large free memory block.
  if (!setupAudio()) {
    Serial.println("[AUDIO] Audio disabled — restarting in 5 s");
    delay(5000);
    ESP.restart();
  }

  connectWiFi();
  mqtt.setKeepAlive(60);
  mqtt.setBufferSize(1024);             // incoming commands + status JSON
  mqtt.setCallback(onMqttMessage);
  reconnectMQTT();

  Serial.println("[INFO] Ready.");
}

void loop() {
  if (WiFi.status() != WL_CONNECTED || !mqtt.connected()) reconnectMQTT();
  mqtt.loop();

  pollGPS();
  serviceDetection();
  serviceFetches();
  serviceLive();

  static uint32_t lastStatusMs = 0;
  if (millis() - lastStatusMs >= STATUS_INTERVAL_MS) {
    lastStatusMs = millis();
    publishStatus();
  }

  static uint32_t lastPrintMs = 0;
  if (millis() - lastPrintMs > 250) {
    lastPrintMs = millis();
    int32_t peak = lastPeak;
    int bars = constrain((int)map(peak, 0, 262144, 0, 40), 0, 40);
    Serial.printf("Vol:%6d bg:%6d gps:%s time:%s pps:%s%s |",
                  (int)peak, (int)lastBg, gpsState(),
                  timeValid ? "OK" : "--", ppsOk() ? "OK" : "--",
                  liveOn ? " LIVE" : "");
    for (int i = 0; i < bars; i++) Serial.print('|');
    Serial.println();
  }

  delay(2);
}
