#ifndef QUIP_BRIDGE_H
#define QUIP_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Event kinds packed in upper 32 bits of quip_bridge_poll_event return value.
#define QUIP_EV_NONE                 0u
#define QUIP_EV_PTT_DOWN             1u
#define QUIP_EV_PTT_UP               2u
#define QUIP_EV_PTT_CANCEL           3u
#define QUIP_EV_LIVE_UPDATE          4u
#define QUIP_EV_FINAL_READY          5u
#define QUIP_EV_CORRECTION_OBSERVED  6u
#define QUIP_EV_TRAY_SHOW            7u
#define QUIP_EV_TRAY_QUIT            8u
#define QUIP_EV_ENGINE_STATE         9u
#define QUIP_EV_MODEL_DOWNLOAD      10u

// Delivery modes packed in upper 32 bits of quip_bridge_deliver_text return value.
#define QUIP_DELIVER_PASTED          1u
#define QUIP_DELIVER_CLIPBOARD       2u

int32_t  quip_bridge_init(const uint8_t *models_dir, size_t models_dir_len,
                          const uint8_t *assets_dir, size_t assets_dir_len);
void     quip_bridge_shutdown(void);
int32_t  quip_bridge_wake_fd(void);

// Returns (event_kind << 32) | payload_len.
uint64_t quip_bridge_poll_event(uint8_t *payload_buf, size_t payload_cap);

// Permission bitmask: bit0=mic, bit1=accessibility, bit2=input_monitoring.
uint32_t quip_bridge_permissions(void);
void     quip_bridge_request_mic_permission(void);
void     quip_bridge_open_privacy_pane(int32_t kind);

// Audio input devices & live level.
int32_t  quip_bridge_list_mics(uint8_t *buf, size_t cap);
void     quip_bridge_set_mic(const uint8_t *uid, size_t uid_len);
void     quip_bridge_get_wave_bars(float *bars, size_t count);

// TinyASR configuration & lifecycle.
void     quip_bridge_configure_asr(const uint8_t *pack_id, size_t pack_id_len,
                                   const uint8_t *lang_mode, size_t lang_mode_len,
                                   int32_t standby_idle_sec, int32_t sound_cues);
void     quip_bridge_set_bias_context(const uint8_t *title, size_t title_len,
                                      const uint8_t *caption, size_t caption_len,
                                      const uint8_t *desc, size_t desc_len);
void     quip_bridge_prewarm_asr(void);
void     quip_bridge_hibernate_asr(void);
int32_t  quip_bridge_engine_status(uint8_t *buf, size_t cap);
int32_t  quip_bridge_unpack_bundled_models(void);
void     quip_bridge_download_pack(const uint8_t *pack_id, size_t pack_id_len,
                                   const uint8_t *url, size_t url_len);

// Push-to-talk manual start/stop (for UI test / fallback) and live preview fetch.
void     quip_bridge_begin_capture(void);
void     quip_bridge_finish_capture(void);
void     quip_bridge_cancel_capture(void);
int32_t  quip_bridge_get_live_preview(uint8_t *buf, size_t cap);

// Delivery & post-dictation edit watch. Returns (delivery_mode << 32) | app_label_len.
uint64_t quip_bridge_deliver_text(const uint8_t *text, size_t text_len,
                                  int32_t auto_watch_corrections,
                                  uint8_t *out_app, size_t out_app_cap);
void     quip_bridge_copy_clipboard(const uint8_t *text, size_t text_len);
void     quip_bridge_set_tray_state(int32_t state);
void     quip_bridge_set_dock_visible(int32_t visible);
void     quip_bridge_reveal_path(const uint8_t *path, size_t path_len);
void     quip_bridge_activate_app(void);
void     quip_bridge_play_cue(int32_t kind); // 0=start, 1=done, 2=cancel

// System helpers.
int32_t  quip_bridge_get_home_dir(uint8_t *buf, size_t cap);
int64_t  quip_bridge_now_ms(void);
int32_t  quip_bridge_get_focused_context(uint8_t *buf, size_t cap);
void     quip_bridge_overlay_origin(float w, float h, float *xy_out, size_t xy_cap);
void     quip_bridge_relaunch_app(void);
void     quip_bridge_trim_memory(void);

#ifdef __cplusplus
}
#endif

#endif // QUIP_BRIDGE_H
